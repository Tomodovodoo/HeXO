// The calling thread's last error, which the C interface reports.
#pragma once
#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>

namespace gumbel {
// Up to 1023 bytes of text, without a destructor: MinGW frees a native thread's thread_local storage before it runs
// the destructors in it, so a string there corrupts the heap when a worker that reported an error ends.
class Message {
 char text[1024]={};
public:
 Message& operator=(std::string_view s){
  const size_t size=std::min(s.size(),sizeof text-1);std::memcpy(text,s.data(),size);text[size]=0;return *this;
 }
 const char* c_str()const {return text;}
 operator std::string()const {return text;}
};
extern constinit thread_local Message error;
}
