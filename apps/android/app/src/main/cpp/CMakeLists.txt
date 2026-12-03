cmake_minimum_required(VERSION 3.22.1)
project(visageweave_mnn)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(mnn SHARED IMPORTED)
set_target_properties(mnn PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libMNN.so"
)

add_library(visageweave_mnn SHARED mnn_jni.cpp)

target_include_directories(visageweave_mnn PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

find_library(log-lib log)

target_link_libraries(visageweave_mnn
    mnn
    ${log-lib}
)
