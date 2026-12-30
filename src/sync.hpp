#pragma once
#include <chrono>
#include <condition_variable>
#include <mutex>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// The mutex and condition variables of short sections that many threads enter often. On Windows they are the system's own: a
// thread that finds the mutex taken spins for a moment before it sleeps. Those of MinGW's runtime sleep at once, and need several
// calls to the system for every thread they wake. (POSIX has a function sync, so the namespace cannot have that name.)
namespace locks {
#ifdef _WIN32
class Mutex {
 friend class Condition;SRWLOCK state=SRWLOCK_INIT;
public:
 Mutex()=default;Mutex(const Mutex&)=delete;Mutex& operator=(const Mutex&)=delete;
 void lock(){AcquireSRWLockExclusive(&state);}
 bool try_lock(){return TryAcquireSRWLockExclusive(&state);}
 void unlock(){ReleaseSRWLockExclusive(&state);}
};
// As std::condition_variable, in whole milliseconds.
class Condition {
 using Clock=std::chrono::steady_clock;using Lock=std::unique_lock<Mutex>;
 CONDITION_VARIABLE state=CONDITION_VARIABLE_INIT;
 void sleep(Lock& lock,DWORD ms){SleepConditionVariableSRW(&state,&lock.mutex()->state,ms,0);}
public:
 Condition()=default;Condition(const Condition&)=delete;Condition& operator=(const Condition&)=delete;
 void notify_one(){WakeConditionVariable(&state);}
 void notify_all(){WakeAllConditionVariable(&state);}
 void wait_until(Lock& lock,Clock::time_point end){
  if(const auto now=Clock::now();now<end)sleep(lock,DWORD(std::chrono::ceil<std::chrono::milliseconds>(end-now).count()));
 }
 template<class Ready> void wait(Lock& lock,Ready ready){while(!ready())sleep(lock,INFINITE);}
 template<class Ready> bool wait_for(Lock& lock,std::chrono::duration<double,std::milli> time,Ready ready){
  for(const auto end=Clock::now()+std::chrono::ceil<Clock::duration>(time);!ready();wait_until(lock,end))if(Clock::now()>=end)return false;
  return true;
 }
};
#else
using Mutex=std::mutex;using Condition=std::condition_variable;
#endif
}
