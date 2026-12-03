package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/pion/webrtc/v4"
)

func TestGatewayHealthzAndOfferLifecycle(t *testing.T) {
	gw := NewGateway()
	srv := httptest.NewServer(gw.Handler())
	defer srv.Close()

	// 1. Healthz check
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz failed: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}

	// 2. Create a real client PeerConnection offer to test Go pion SDP negotiation
	pc, err := buildPeerConnection(nil)
	if err != nil {
		t.Fatalf("buildPeerConnection failed: %v", err)
	}
	defer func() { _ = pc.Close() }()

	if _, err = pc.AddTransceiverFromKind(webrtc.RTPCodecTypeVideo); err != nil {
		t.Fatalf("AddTransceiver failed: %v", err)
	}
	offer, err := pc.CreateOffer(nil)
	if err != nil {
		t.Fatalf("CreateOffer failed: %v", err)
	}
	if err = pc.SetLocalDescription(offer); err != nil {
		t.Fatalf("SetLocalDescription failed: %v", err)
	}

	body, _ := json.Marshal(offerRequest{
		SDP:  offer.SDP,
		Type: offer.Type.String(),
	})
	offerResp, err := http.Post(srv.URL+"/gw/sessions/sess_test_1/offer", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST /offer failed: %v", err)
	}
	defer func() { _ = offerResp.Body.Close() }()
	if offerResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /offer, got %d", offerResp.StatusCode)
	}
	var ans offerResponse
	if err = json.NewDecoder(offerResp.Body).Decode(&ans); err != nil {
		t.Fatalf("decode answer failed: %v", err)
	}
	if ans.Type != "answer" || ans.SDP == "" {
		t.Fatalf("unexpected answer: %+v", ans)
	}

	// 3. Delete session cleanly
	delReq, _ := http.NewRequest(http.MethodDelete, srv.URL+"/gw/sessions/sess_test_1", nil)
	delResp, err := http.DefaultClient.Do(delReq)
	if err != nil {
		t.Fatalf("DELETE failed: %v", err)
	}
	_ = delResp.Body.Close()
	if delResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from DELETE, got %d", delResp.StatusCode)
	}
}
