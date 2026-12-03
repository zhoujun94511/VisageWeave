package main

import (
	"encoding/json"
	"flag"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/pion/interceptor"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

type iceServerDTO struct {
	URLs       any    `json:"urls"`
	Username   string `json:"username,omitempty"`
	Credential string `json:"credential,omitempty"`
}

type offerRequest struct {
	SDP        string         `json:"sdp"`
	Type       string         `json:"type"`
	ICEServers []iceServerDTO `json:"ice_servers,omitempty"`
}

type offerResponse struct {
	SDP  string `json:"sdp"`
	Type string `json:"type"`
}

type iceCandidateRequest struct {
	Candidate     string  `json:"candidate"`
	SDPMid        *string `json:"sdp_mid,omitempty"`
	SDPMLineIndex *uint16 `json:"sdp_mline_index,omitempty"`
}

type gwSession struct {
	id         string
	pc         *webrtc.PeerConnection
	outTrack   *webrtc.TrackLocalStaticRTP
	mu         sync.Mutex
	workerConn *websocket.Conn
	pendingICE []webrtc.ICECandidateInit
	closed     bool
}

func (s *gwSession) setWorker(conn *websocket.Conn) {
	s.mu.Lock()
	old := s.workerConn
	s.workerConn = conn
	s.mu.Unlock()
	if old != nil {
		_ = old.Close()
	}
}

func (s *gwSession) forwardRTPToWorker(raw []byte) {
	s.mu.Lock()
	conn := s.workerConn
	closed := s.closed
	s.mu.Unlock()
	if closed || conn == nil {
		return
	}
	_ = conn.SetWriteDeadline(time.Now().Add(100 * time.Millisecond))
	if err := conn.WriteMessage(websocket.BinaryMessage, raw); err != nil {
		s.mu.Lock()
		if s.workerConn == conn {
			s.workerConn = nil
		}
		s.mu.Unlock()
		_ = conn.Close()
	}
}

func (s *gwSession) close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	conn := s.workerConn
	s.workerConn = nil
	pc := s.pc
	s.mu.Unlock()

	if conn != nil {
		_ = conn.Close()
	}
	if pc != nil {
		_ = pc.Close()
	}
}

type Gateway struct {
	mu       sync.RWMutex
	sessions map[string]*gwSession
	upgrader websocket.Upgrader
}

func NewGateway() *Gateway {
	return &Gateway{
		sessions: make(map[string]*gwSession),
		upgrader: websocket.Upgrader{
			CheckOrigin: func(r *http.Request) bool { return true },
		},
	}
}

func buildPeerConnection(iceDTOs []iceServerDTO) (*webrtc.PeerConnection, error) {
	m := &webrtc.MediaEngine{}
	if err := m.RegisterDefaultCodecs(); err != nil {
		return nil, err
	}
	i := &interceptor.Registry{}
	if err := webrtc.RegisterDefaultInterceptors(m, i); err != nil {
		return nil, err
	}
	api := webrtc.NewAPI(webrtc.WithMediaEngine(m), webrtc.WithInterceptorRegistry(i))

	var iceServers []webrtc.ICEServer
	for _, s := range iceDTOs {
		var urls []string
		switch v := s.URLs.(type) {
		case string:
			if strings.TrimSpace(v) != "" {
				urls = []string{v}
			}
		case []any:
			for _, item := range v {
				if str, ok := item.(string); ok && strings.TrimSpace(str) != "" {
					urls = append(urls, str)
				}
			}
		}
		if len(urls) > 0 {
			iceServers = append(iceServers, webrtc.ICEServer{
				URLs:       urls,
				Username:   s.Username,
				Credential: s.Credential,
			})
		}
	}

	return api.NewPeerConnection(webrtc.Configuration{
		ICEServers: iceServers,
	})
}

func (g *Gateway) getOrDropSession(id string) *gwSession {
	g.mu.RLock()
	sess := g.sessions[id]
	g.mu.RUnlock()
	return sess
}

func (g *Gateway) handleHealthz(w http.ResponseWriter, r *http.Request) {
	g.mu.RLock()
	count := len(g.sessions)
	g.mu.RUnlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":          "ok",
		"engine":          "pion/webrtc/v4",
		"active_sessions": count,
	})
}

func (g *Gateway) handleSessionRoutes(w http.ResponseWriter, r *http.Request) {
	// Routes:
	//   POST   /gw/sessions/{id}/offer
	//   POST   /gw/sessions/{id}/ice
	//   DELETE /gw/sessions/{id}
	//   WS     /gw/sessions/{id}/rtp
	trimmed := strings.TrimPrefix(r.URL.Path, "/gw/sessions/")
	parts := strings.Split(strings.Trim(trimmed, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		http.NotFound(w, r)
		return
	}
	sessionID := parts[0]
	action := ""
	if len(parts) > 1 {
		action = parts[1]
	}

	switch {
	case r.Method == http.MethodPost && action == "offer":
		g.handleOffer(w, r, sessionID)
	case r.Method == http.MethodPost && action == "ice":
		g.handleICE(w, r, sessionID)
	case r.Method == http.MethodDelete && action == "":
		g.handleDelete(w, r, sessionID)
	case action == "rtp":
		g.handleWorkerWS(w, r, sessionID)
	default:
		http.NotFound(w, r)
	}
}

func selectPreferredVideoCodec(sdp string) string {
	// Parse m=video payload types in preference order and match against a=rtpmap:<pt> <codec>/90000
	ptCodec := make(map[string]string)
	var mOrder []string
	inVideo := false
	for _, rawLine := range strings.Split(sdp, "\n") {
		line := strings.TrimSpace(rawLine)
		if strings.HasPrefix(line, "m=") {
			inVideo = strings.HasPrefix(line, "m=video ")
			if inVideo {
				fields := strings.Fields(line)
				if len(fields) > 3 {
					mOrder = fields[3:]
				}
			}
			continue
		}
		if inVideo && strings.HasPrefix(line, "a=rtpmap:") {
			rest := strings.TrimPrefix(line, "a=rtpmap:")
			parts := strings.SplitN(rest, " ", 2)
			if len(parts) == 2 {
				pt := strings.TrimSpace(parts[0])
				codecUpper := strings.ToUpper(parts[1])
				if strings.HasPrefix(codecUpper, "H264/") {
					ptCodec[pt] = webrtc.MimeTypeH264
				} else if strings.HasPrefix(codecUpper, "VP8/") {
					ptCodec[pt] = webrtc.MimeTypeVP8
				}
			}
		}
	}
	for _, pt := range mOrder {
		if mime, ok := ptCodec[pt]; ok {
			return mime
		}
	}
	return webrtc.MimeTypeVP8
}

func (g *Gateway) handleOffer(w http.ResponseWriter, r *http.Request, sessionID string) {
	var req offerRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "invalid offer JSON", http.StatusBadRequest)
		return
	}
	if strings.TrimSpace(req.SDP) == "" {
		http.Error(w, "missing sdp", http.StatusBadRequest)
		return
	}

	// Replace any prior session cleanly
	g.mu.Lock()
	if old := g.sessions[sessionID]; old != nil {
		delete(g.sessions, sessionID)
		go old.close()
	}
	g.mu.Unlock()

	pc, err := buildPeerConnection(req.ICEServers)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	outMime := selectPreferredVideoCodec(req.SDP)
	outTrack, err := webrtc.NewTrackLocalStaticRTP(
		webrtc.RTPCodecCapability{MimeType: outMime},
		"video",
		"visageweave-"+sessionID,
	)
	if err != nil {
		_ = pc.Close()
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if _, err = pc.AddTrack(outTrack); err != nil {
		_ = pc.Close()
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	sess := &gwSession{
		id:       sessionID,
		pc:       pc,
		outTrack: outTrack,
	}

	pc.OnTrack(func(remote *webrtc.TrackRemote, receiver *webrtc.RTPReceiver) {
		if remote.Kind() != webrtc.RTPCodecTypeVideo {
			return
		}
		buf := make([]byte, 1600)
		for {
			n, _, readErr := remote.Read(buf)
			if readErr != nil {
				return
			}
			// Forward raw RTP packet to Python GPU inference worker if connected,
			// otherwise echo cleanly as zero-stall passthrough.
			sess.mu.Lock()
			hasWorker := sess.workerConn != nil
			sess.mu.Unlock()
			if hasWorker {
				cp := make([]byte, n)
				copy(cp, buf[:n])
				sess.forwardRTPToWorker(cp)
			} else {
				var pkt rtp.Packet
				if pkt.Unmarshal(buf[:n]) == nil {
					_ = outTrack.WriteRTP(&pkt)
				}
			}
		}
	})

	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		if state == webrtc.PeerConnectionStateFailed || state == webrtc.PeerConnectionStateClosed {
			g.mu.Lock()
			if g.sessions[sessionID] == sess {
				delete(g.sessions, sessionID)
			}
			g.mu.Unlock()
			sess.close()
		}
	})

	sdpType := webrtc.NewSDPType(req.Type)
	if sdpType == webrtc.SDPTypeUnknown {
		sdpType = webrtc.SDPTypeOffer
	}
	if err = pc.SetRemoteDescription(webrtc.SessionDescription{
		Type: sdpType,
		SDP:  req.SDP,
	}); err != nil {
		_ = pc.Close()
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	answer, err := pc.CreateAnswer(nil)
	if err != nil {
		_ = pc.Close()
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	gatherComplete := webrtc.GatheringCompletePromise(pc)
	if err = pc.SetLocalDescription(answer); err != nil {
		_ = pc.Close()
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	select {
	case <-gatherComplete:
	case <-time.After(3 * time.Second):
	}

	g.mu.Lock()
	g.sessions[sessionID] = sess
	g.mu.Unlock()

	localDesc := pc.LocalDescription()
	if localDesc == nil {
		localDesc = &answer
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(offerResponse{
		SDP:  localDesc.SDP,
		Type: localDesc.Type.String(),
	})
}

func (g *Gateway) handleICE(w http.ResponseWriter, r *http.Request, sessionID string) {
	sess := g.getOrDropSession(sessionID)
	if sess == nil {
		http.NotFound(w, r)
		return
	}
	var req iceCandidateRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil {
		http.Error(w, "invalid candidate JSON", http.StatusBadRequest)
		return
	}
	cand := webrtc.ICECandidateInit{
		Candidate:     req.Candidate,
		SDPMid:        req.SDPMid,
		SDPMLineIndex: req.SDPMLineIndex,
	}
	if err := sess.pc.AddICECandidate(cand); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"ok":true}`))
}

func (g *Gateway) handleDelete(w http.ResponseWriter, r *http.Request, sessionID string) {
	g.mu.Lock()
	sess := g.sessions[sessionID]
	delete(g.sessions, sessionID)
	g.mu.Unlock()
	if sess != nil {
		sess.close()
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"closed":true}`))
}

func (g *Gateway) handleWorkerWS(w http.ResponseWriter, r *http.Request, sessionID string) {
	sess := g.getOrDropSession(sessionID)
	if sess == nil {
		http.NotFound(w, r)
		return
	}
	conn, err := g.upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	sess.setWorker(conn)
	defer func() {
		sess.mu.Lock()
		if sess.workerConn == conn {
			sess.workerConn = nil
		}
		sess.mu.Unlock()
		_ = conn.Close()
	}()

	for {
		msgType, raw, err := conn.ReadMessage()
		if err != nil {
			return
		}
		if msgType != websocket.BinaryMessage || len(raw) < 12 {
			continue
		}
		var pkt rtp.Packet
		if pkt.Unmarshal(raw) == nil {
			_ = sess.outTrack.WriteRTP(&pkt)
		}
	}
}

func (g *Gateway) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", g.handleHealthz)
	mux.HandleFunc("/gw/sessions/", g.handleSessionRoutes)
	return mux
}

func main() {
	defaultAddr := os.Getenv("MEDIA_GW_ADDR")
	if defaultAddr == "" {
		defaultAddr = "127.0.0.1:8012"
	}
	addr := flag.String("addr", defaultAddr, "HTTP/WebSocket listen address")
	flag.Parse()

	gw := NewGateway()
	log.Printf("[visageweave-media-gw] pion/webrtc/v4 listening on %s", *addr)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           gw.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}
