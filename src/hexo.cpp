#include "hexo.hpp"
#include "nnue.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Cell {
    int64_t q=0, r=0;
    bool operator==(const Cell&) const = default;
    bool operator<(const Cell& b) const { return q != b.q ? q < b.q : r < b.r; }
    Cell operator+(Cell b) const { return {q+b.q,r+b.r}; }
    Cell operator*(int n) const { return {q*n,r*n}; }
};
constexpr uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
struct CellHash {
    size_t operator()(Cell c) const { return mix(uint64_t(c.q)) ^ mix(uint64_t(c.r)+0x123456789abcdefULL); }
};
constexpr Cell axes[]={{1,0},{0,1},{1,-1}};
struct Window {
    Cell start;
    int axis;
    bool operator==(const Window&) const = default;
};
struct WindowHash {
    size_t operator()(const Window& w) const {
        constexpr uint64_t directions[]={mix(51),mix(52),mix(53)};
        return CellHash{}(w.start)^directions[w.axis];
    }
};
using Counts = std::array<uint8_t,2>;
struct WindowData { Counts counts{}; uint16_t pattern=0; uint8_t empty=63; };
// Search repeatedly creates and removes the same six-cell windows. An open
// table avoids a heap allocation on every make/undo and keeps probes contiguous.
// Backshift deletion leaves no tombstones to accumulate during long searches.
struct WindowTable {
    struct Slot {
        Cell start{};
        uint64_t hash=0;
        WindowData data{};
        uint8_t axis=0;
        Window key() const { return {start,axis}; }
    };
    std::vector<Slot> slots=std::vector<Slot>(128);
    size_t count=0;
    std::vector<WindowData> dense;
    std::vector<uint64_t> dense_used;
    // The six windows of one axis through a cell are adjacent: rows hold a
    // line and columns the position along it, so a placement touches few cache lines.
    static constexpr int dense_size=4*64*64;
    static int dense_index(int64_t start_q,int64_t start_r,int axis) {
        if(start_q < -32 || start_q>=32 || start_r < -32 || start_r>=32) return -1;
        const auto q=int(start_q)+32,r=int(start_r)+32;
        return axis==0?r*64+q:axis==1?64*64+q*64+r:2*64*64+(q+r)*64+q;
    }
    static int dense_index(Window w) {return dense_index(w.start.q,w.start.r,w.axis);}
    struct View {
        const WindowTable& table;
        struct Iterator {
            const WindowTable* table;size_t index;
            void skip() {
                const auto n=table->dense.size();
                if(index<n) {
                    size_t word=index/64;auto bits=table->dense_used[word]&(~uint64_t(0)<<(index%64));
                    while(!bits && ++word<table->dense_used.size()) bits=table->dense_used[word];
                    index=bits?word*64+std::countr_zero(bits):n;
                }
                while(index>=n && index<n+table->slots.size() && !table->slots[index-n].hash) ++index;
            }
            Slot operator*() const {
                if(index>=table->dense.size()) return table->slots[index-table->dense.size()];
                const auto row=int64_t(index/64),column=int64_t(index%64);
                const auto a=std::min<size_t>(2,index/(64*64));
                const auto q=a==0?column:a==1?row-64:column,r=a==0?row:a==1?column:row-128-column;
                return {Cell{q-32,r-32},1,table->dense[index],uint8_t(a)};
            }
            Iterator& operator++(){++index;skip();return *this;}
            bool operator!=(const Iterator& other) const{return index!=other.index;}
        };
        Iterator begin() const {Iterator it{&table,0};it.skip();return it;}
        Iterator end() const {return {&table,table.dense.size()+table.slots.size()};}
    };
    View all() const {return {*this};}
    static uint64_t hash(Window w) { auto h=WindowHash{}(w);return h?h:1; }
    const WindowData* find(Window w) const {
        const int index=dense.empty()?-1:dense_index(w);
        if(index>=0) return dense[index].pattern?&dense[index]:nullptr;
        auto h=hash(w);size_t i=h&(slots.size()-1);
        while(slots[i].hash) {
            if(slots[i].hash==h && slots[i].key()==w) return &slots[i].data;
            i=(i+1)&(slots.size()-1);
        }
        return nullptr;
    }
    WindowData& get(Window w) {return get(w.start.q,w.start.r,w.axis);}
    // Scalar arguments and a separate sparse path let the placement loop
    // inline the dense lookup without building a window key in memory.
    WindowData& get(int64_t q,int64_t r,int axis) {
        const int index=dense.empty()?-1:dense_index(q,r,axis);
        if(index>=0) {dense_used[index/64]|=uint64_t(1)<<(index%64);return dense[index];}
        return sparse({{q,r},axis});
    }
    WindowData& sparse(Window w) {
        if((count+1)*4>=slots.size()*3) {
            auto old=std::move(slots);slots=std::vector<Slot>(old.size()*2);count=0;
            for(const auto& s:old) if(s.hash) get(s.key())=s.data;
        }
        auto h=hash(w);size_t i=h&(slots.size()-1);
        while(slots[i].hash) {
            if(slots[i].hash==h && slots[i].key()==w) return slots[i].data;
            i=(i+1)&(slots.size()-1);
        }
        slots[i]={w.start,h,{},uint8_t(w.axis)};++count;return slots[i].data;
    }
    void erase(Window w) {
        const int index=dense.empty()?-1:dense_index(w);
        if(index>=0) {dense_used[index/64]&=~(uint64_t(1)<<(index%64));dense[index]={};return;}
        auto h=hash(w);const size_t mask=slots.size()-1;size_t hole=h&mask;
        while(slots[hole].hash!=h || !(slots[hole].key()==w)) hole=(hole+1)&mask;
        for(size_t next=(hole+1)&mask;slots[next].hash;next=(next+1)&mask) {
            size_t home=slots[next].hash&mask;
            if(((next-home)&mask)>=((next-hole)&mask)) {
                slots[hole]=slots[next];hole=next;
            }
        }
        slots[hole]={};--count;
    }
    // Keeps the windows near the origin in the flat table from now on.
    void flatten() {
        const auto old=std::move(slots);slots=std::vector<Slot>(128);count=0;
        dense.resize(dense_size);dense_used.resize(dense_size/64);
        for(const auto& s:old) if(s.hash) get(s.key())=s.data;
    }
};
// Search restores the board before this guard reinstates the original sparse
// layout. Only current line counts are stored; no search values survive.
struct DenseWindows {
    WindowTable& table;
    std::vector<WindowTable::Slot> saved;
    size_t count=0;
    bool enabled=false;
    DenseWindows(WindowTable& table,bool use):table(table),enabled(use && table.dense.empty()) {
        if(enabled) {saved=table.slots;count=table.count;table.flatten();}
    }
    ~DenseWindows() {
        if(!enabled) return;
        table.dense.clear();table.dense_used.clear();table.slots=std::move(saved);table.count=count;
    }
};
constexpr int powers[]={1,3,9,27,81,243};
constexpr int weight[]={0,1,12,150,2400,24000,1000000};
struct CountScore { int value=0;std::array<int,2> gain{};bool promising=false; };
constexpr auto count_scores=[] {
    std::array<CountScore,64> result{};
    for(int a=0;a<=6;++a) for(int b=0;b<=6;++b) {
        auto& out=result[a+8*b];
        out.value=b==0?weight[a]:a==0?-weight[b]:0;
        out.promising=(a>=2 && b==0) || (b>=2 && a==0);
        if(a+b>=6) continue;
        if(!b) {out.gain[0]+=weight[a+1]-weight[a];out.gain[1]+=(weight[a+1]-weight[a])*3/4;}
        if(!a) {out.gain[1]+=weight[b+1]-weight[b];out.gain[0]+=(weight[b+1]-weight[b])*3/4;}
    }
    return result;
}();
const CountScore& count_score(Counts n) {return count_scores[n[0]+8*n[1]];}
int value(Counts c) { return count_score(c).value; }
// Native's candidate cache stores the exact change from placing either colour.
// Keep this separate from the count scores used by the shared board operations.
struct PlacementScore {
    std::array<int,2> scalar{};
    std::array<int,4> setups{};
};
constexpr auto placement_scores=[] {
    std::array<PlacementScore,64> result{};
    for(int a=0;a<=5;++a) for(int b=0;b<6-a;++b) {
        auto& out=result[a+8*b];const int before[2]={a,b};
        const int value=b==0?weight[a]:a==0?-weight[b]:0;
        for(int p=0;p<2;++p) {
            int next[2]={a,b};++next[p];
            const int after=next[1]==0?weight[next[0]]:next[0]==0?-weight[next[1]]:0;
            out.scalar[p]=(after-value)*(p==0?1:-1);
            for(int side=0;side<2;++side)
                out.setups[2*p+side]=int(next[side]==3 && !next[1-side])-int(before[side]==3 && !before[1-side]);
        }
    }
    return result;
}();
const PlacementScore& placement_score(Counts n) {return placement_scores[n[0]+8*n[1]];}
struct Pressure {
    int64_t raw=0;
    std::array<Cell,2> common{};
    int shared=0,windows=0;
    void add(Window w,Counts n,unsigned gaps) {
        if(n[0] && n[1]) return;
        int count=std::max(n[0],n[1]);
        if(count<4 || count>=6) return;
        raw+=weight[count];
        std::array<Cell,2> empty{};int size=0;
        for(;gaps;gaps&=gaps-1) empty[size++]=w.start+axes[w.axis]*int(std::countr_zero(gaps));
        if(!windows++) {common=empty;shared=size;return;}
        int keep=0;
        for(int i=0;i<shared;++i) for(int j=0;j<size;++j)
            if(common[i]==empty[j]) {common[keep++]=common[i];break;}
        shared=keep;
    }
    int blocks() const {return windows?(shared?1:2):0;}
    int64_t excess() const {return raw-weight[4]*blocks();}
};
struct Undo { Cell c; int player,remaining,winner; };
struct Center {
    std::array<int32_t,3> codes{};
    std::array<int32_t,32> sum{};
};
struct CenterTable {
    struct Slot { Cell key{}; uint64_t hash=0; Center data{}; };
    std::vector<Slot> slots;
    size_t count=0;
    static uint64_t hash(Cell c) {auto h=CellHash{}(c);return h?h:1;}
    const Center* find(Cell c) const {
        if(slots.empty()) return nullptr;
        auto h=hash(c);size_t i=h&(slots.size()-1);
        while(slots[i].hash) {
            if(slots[i].hash==h && slots[i].key==c) return &slots[i].data;
            i=(i+1)&(slots.size()-1);
        }
        return nullptr;
    }
    Center& get(Cell c,const nnue::Model& model) {
        if(slots.empty()) slots.resize(128);
        if((count+1)*4>=slots.size()*3) {
            auto old=std::move(slots);slots=std::vector<Slot>(old.size()*2);count=0;
            for(const auto& s:old) if(s.hash) get(s.key,model)=s.data;
        }
        auto h=hash(c);size_t i=h&(slots.size()-1);
        while(slots[i].hash) {
            if(slots[i].hash==h && slots[i].key==c) return slots[i].data;
            i=(i+1)&(slots.size()-1);
        }
        slots[i]={c,h,{}};++count;
        for(int j=0;j<32;++j) slots[i].data.sum[j]=3*model.row(0)[j];
        return slots[i].data;
    }
    void erase(Cell c) {
        auto h=hash(c);size_t mask=slots.size()-1,hole=h&mask;
        while(slots[hole].hash!=h || !(slots[hole].key==c)) hole=(hole+1)&mask;
        for(size_t next=(hole+1)&mask;slots[next].hash;next=(next+1)&mask) {
            size_t home=slots[next].hash&mask;
            if(((next-home)&mask)>=((next-hole)&mask)) {slots[hole]=slots[next];hole=next;}
        }
        slots[hole]={};--count;
    }
};
struct CandidateData {
    std::array<int,2> gain{};
    // An empty board contributes one point in each of 18 windows.
    std::array<int,2> scalar{18,18};
    std::array<uint32_t,2> attack{}; // Six containing windows per axis.
    int nearby=0,lines=0;
    std::array<int8_t,4> setups{}; // At most 18 windows change per placement.
    bool occupied=false;
};
struct CandidateCache {
    struct Slot {Cell cell{};CandidateData data{};};
    std::vector<Slot> slots;
    // Compact records avoid scanning empty buckets. The coordinate index is
    // only a fast lookup; distant cells use the same records through outside.
    std::vector<uint32_t> lookup;
    std::unordered_map<Cell,uint32_t,CellHash> outside;
    size_t count=0;
    std::array<int,2> empty_gain{};
    bool adjusted=false;
    static int index(Cell c) {
        if(c.q < -64 || c.q>=64 || c.r < -64 || c.r>=64) return -1;
        return int((c.q+64)*128+c.r+64);
    }
    void reserve(size_t n) {slots.reserve(n);lookup.resize(128*128);}
    const CandidateData* find(Cell c) const {
        const int i=index(c);
        uint32_t id=0;
        if(i>=0) id=lookup[i];
        else {auto found=outside.find(c);if(found!=outside.end()) id=found->second;}
        return id?&slots[id-1].data:nullptr;
    }
    CandidateData& get(Cell c) {
        const int i=index(c);
        if(i>=0 && lookup[i]) return slots[lookup[i]-1].data;
        return add(c,i);
    }
    CandidateData& add(Cell c,int i) {
        auto& id=i>=0?lookup[i]:outside[c];
        if(!id) {slots.push_back({c,CandidateData{empty_gain}});id=uint32_t(++count);}
        return slots[id-1].data;
    }
};
struct Board {
    std::unordered_map<Cell,int,CellHash> cells;
    WindowTable windows;
    std::array<std::unordered_set<Window,WindowHash>,2> threats;
    std::vector<Undo> history;
    int player=0,remaining=1,winner=-1;
    int64_t evaluation=0;
    std::array<int,2> threes{};
    int64_t learned_score=0;
    std::array<int32_t,729> features{},adjustment{};
    uint64_t stones_hash=0;
    nnue::Handle model;
    CenterTable centers;
    std::array<int64_t,64> pool{};
    std::array<int64_t,2> stone_counts{};
    CandidateCache* candidates=nullptr;
    // Set on an empty board, for the rules and completions() alone: the evaluation's sums stay zero.
    bool plain=false;
    static int count_gain(Counts n,int p) {
        return count_score(n).gain[p];
    }
    int window_gain(Counts n,int pattern,int k,int p) const {
        int delta=adjustment[pattern+(p+1)*powers[k]]-adjustment[pattern];
        return count_gain(n,p)+(p==0?delta:-delta);
    }
    static bool promising(Counts n) { return count_score(n).promising; }
    void candidate_nearby(Cell c,int delta) {
        if(!candidates) return;
        candidates->get(c).occupied=delta>0;
        for(int q=-2;q<=2;++q) for(int r=std::max(-2,-q-2);r<=std::min(2,-q+2);++r)
            candidates->get(c+Cell{q,r}).nearby+=delta;
    }
    void nn_update(Cell c,int p,int delta) {
        if(!model) return;
        auto change=[&](Cell target,int axis,int digit,bool all_axes) {
            auto& center=centers.get(target,*model);
            const auto before=center.sum;
            for(int d=0;d<3;++d) if(all_axes || d==axis) {
                int old=center.codes[d];
                center.codes[d]+=delta*(p+1)*nnue::powers[digit];
                const auto* a=model->row(old);const auto* z=model->row(center.codes[d]);
                for(int j=0;j<32;++j) center.sum[j]+=z[j]-a[j];
            }
            for(int j=0;j<32;++j) {
                int positive=std::max(0,center.sum[j])-std::max(0,before[j]);
                pool[j]+=positive;
                // ReLU(-x) = ReLU(x)-x, exactly in the integer accumulator.
                pool[j+32]+=positive-(center.sum[j]-before[j]);
            }
            if(!(center.codes[0]|center.codes[1]|center.codes[2])) centers.erase(target);
        };
        change(c,0,5,true);
        for(int d=0;d<3;++d) for(int k=-5;k<=5;++k) if(k) change(c+axes[d]*k,d,5-k,false);
    }
    void set_model(nnue::Handle next) {
        if(next && next==model) return;
        model=std::move(next);centers=CenterTable{};pool.fill(0);
        adjustment.fill(0);learned_score=0;
        if(model) for(const auto& [c,p]:cells) nn_update(c,p,1);
    }
    std::array<float,4> context() const {
        float n=float(history.size());
        return {remaining==1?1.0f:0.0f,remaining==2?1.0f:0.0f,
            std::log1p(n)/8.0f,float(stone_counts[player]-stone_counts[1-player])/std::max(1.0f,n)};
    }
    std::array<float,68> inputs() const {
        std::array<float,68> out{};
        float scale=1.0f/(256.0f*std::sqrt(float(std::max(size_t(1),centers.count))));
        for(int j=0;j<64;++j) {
            int source=player==1 && j%32<16 ? (j+32)%64:j;
            out[j]=float(pool[source])*scale;
        }
        auto phase=context();std::copy(phase.begin(),phase.end(),out.begin()+64);return out;
    }
    std::array<int32_t,3> codes(Cell c) const {
        if(model) {auto entry=centers.find(c);return entry?entry->codes:std::array<int32_t,3>{};}
        std::array<int32_t,3> out{};
        for(int d=0;d<3;++d) for(int k=-5;k<=5;++k) {
            int p=at(c+axes[d]*k);if(p>=0) out[d]+=(p+1)*nnue::powers[k+5];
        }
        return out;
    }
    std::array<float,4> pair(Cell c) const {
        if(remaining!=1 || history.empty() || history.back().player!=player) return {};
        auto first=history.back().c;int64_t q=c.q-first.q,r=c.r-first.r;
        auto distance=std::max({std::abs(q),std::abs(r),std::abs(q+r)});
        bool axis=q==0 || r==0 || q+r==0;
        return {1,float(axis),float(std::min(int64_t(8),distance))/8.0f,
            axis?float(std::max(int64_t(0),6-distance))/5.0f:0.0f};
    }
    std::array<float,16> rank_context() const {
        std::array<float,16> out{};if(!model) return out;
        auto x=inputs();
        out=model->policy_b;
        for(int j=0;j<64;++j) for(int h=0;h<16;++h) out[h]+=model->policy_w[j*16+h]*x[j];
        for(int j=0;j<4;++j) for(int h=0;h<16;++h) out[h]+=model->policy_w[(96+j)*16+h]*x[64+j];
        return out;
    }
    float rank(Cell c,const std::array<float,16>& shared) const {
        if(!model) return 0;
        auto code=codes(c);std::array<float,32> local{};
        for(int d=0;d<3;++d) {
            auto row=model->row(code[d]+(player+1)*nnue::powers[5]);
            for(int j=0;j<32;++j) local[j]+=float(row[j])/256.0f;
        }
        if(player==1) for(int j=0;j<16;++j) local[j]=-local[j];
        auto correlation=pair(c);float out=model->policy_bias;
        auto hidden=shared;
        for(int j=0;j<32;++j) for(int h=0;h<16;++h) hidden[h]+=model->policy_w[(64+j)*16+h]*local[j];
        for(int j=0;j<4;++j) for(int h=0;h<16;++h) hidden[h]+=model->policy_w[(100+j)*16+h]*correlation[j];
        for(int h=0;h<16;++h) out+=std::max(0.0f,hidden[h])*model->policy_out[h];
        return out;
    }
    int at(Cell c) const { auto it=cells.find(c); return it==cells.end() ? -1 : it->second; }
    bool legal(Cell c) const {
        if(winner>=0 || at(c)>=0) return false;
        // A representation limit, not a spatial crop. Leave ample arithmetic headroom.
        constexpr int64_t limit=1000000000000LL;
        if(c.q < -limit || c.q > limit || c.r < -limit || c.r > limit) return false;
        if(cells.empty()) return c==Cell{0,0};
        for(auto [p,_]:cells) {
            int64_t q=c.q-p.q,r=c.r-p.r;
            if(std::max({std::abs(q),std::abs(r),std::abs(q+r)})<=8) return true;
        }
        return false;
    }
    uint64_t hash() const { return stones_hash ^ mix(100+player*3+remaining) ^ mix(200+winner); }
    // The windows' counts, the threats and the winner after side p gains or loses a stone at c.
    void recount(Cell c,int p,int delta) {
        for(int d=0;d<3;++d) for(int k=0;k<6;++k) {
            const Window w{{c.q-axes[d].q*k,c.r-axes[d].r*k},d};
            auto& data=windows.get(w.start.q,w.start.r,d);
            const int before=data.counts[p],after=before+delta,other=data.counts[1-p];
            data.counts[p]=uint8_t(after);data.pattern=uint16_t(data.pattern+delta*(p+1)*powers[k]);data.empty^=uint8_t(1<<k);
            auto threat=[&](int side,bool is) {if(is) threats[side].insert(w);else threats[side].erase(w);};
            if(!other && (before>=4)!=(after>=4)) threat(p,after>=4);
            if(other>=4 && !before!=!after) threat(1-p,!after);
            if(after>=6) winner=p;
            if(!after && !other) windows.erase(w);
        }
    }
    void update(Cell c,int p,int delta) {
        if(plain) {recount(c,p,delta);return;}
        // Changes to the cached candidate values of one axis, by offset -5..5
        // from c. Up to five windows reach each cell; each record is written once.
        struct Pending {
            std::array<int,2> gain,scalar;std::array<int,4> setups;
            std::array<uint32_t,2> clear,set;int lines;
        };
        for(int d=0;d<3;++d) {
            std::array<Pending,11> pending;unsigned touched=0;
            for(int k=0;k<6;++k) {
                const Cell start=c+axes[d]*(-k);
                auto& data=windows.get(start.q,start.r,d);
                Counts& n=data.counts;
                auto& pattern=data.pattern;
                const auto old_counts=n;const int old_pattern=pattern;
                if(pattern) --features[pattern];
                learned_score-=adjustment[pattern];
                evaluation-=value(n);
                for(int side=0;side<2;++side) if(n[side]==3 && !n[1-side]) --threes[side];
                n[p]+=delta;
                pattern+=delta*(p+1)*powers[k];
                data.empty^=uint8_t(1<<k);
                if(candidates && n[0]+n[1]<6 && old_counts[0]+old_counts[1]<6) {
                    const std::array<int,2> gain_delta={count_gain(n,0)-count_gain(old_counts,0),
                                                       count_gain(n,1)-count_gain(old_counts,1)};
                    const int pattern_delta=adjustment[old_pattern]-adjustment[pattern];
                    const int line_delta=int(promising(n))-int(promising(old_counts));
                    if(candidates->adjusted) {
                        for(unsigned gaps=data.empty & ~(1u<<k);gaps;gaps&=gaps-1) {
                            int j=std::countr_zero(gaps);
                            auto& item=candidates->get(start+axes[d]*j);
                            for(int side=0;side<2;++side) {
                                int change=adjustment[pattern+(side+1)*powers[j]]-
                                           adjustment[old_pattern+(side+1)*powers[j]]+pattern_delta;
                                item.gain[side]+=gain_delta[side]+(side==0?change:-change);
                            }
                            item.lines+=line_delta;
                        }
                    } else if(gain_delta[0] || gain_delta[1] || line_delta) {
                        const auto& before=placement_score(old_counts);const auto& after=placement_score(n);
                        const std::array<bool,2> attacking={n[0]>=3 && !n[1],n[1]>=3 && !n[0]};
                        for(unsigned gaps=data.empty & ~(1u<<k);gaps;gaps&=gaps-1) {
                            const int j=std::countr_zero(gaps);
                            const int offset=j-k+5;
                            if(!(touched>>offset&1)) {pending[offset]={};touched|=1u<<offset;}
                            auto& item=pending[offset];
                            item.gain[0]+=gain_delta[0];item.gain[1]+=gain_delta[1];
                            item.lines+=line_delta;
                            const auto bit=uint32_t(1)<<(d*6+j);
                            for(int side=0;side<2;++side) {
                                item.scalar[side]+=after.scalar[side]-before.scalar[side];
                                item.clear[side]|=bit;
                                if(attacking[side]) item.set[side]|=bit;
                            }
                            for(int i=0;i<4;++i) item.setups[i]+=after.setups[i]-before.setups[i];
                        }
                    }
                }
                if(pattern) ++features[pattern];
                learned_score+=adjustment[pattern];
                evaluation+=value(n);
                for(int side=0;side<2;++side) if(n[side]==3 && !n[1-side]) ++threes[side];
                for(int side=0;side<2;++side) {
                    const bool was=old_counts[side]>=4 && !old_counts[1-side],is=n[side]>=4 && !n[1-side];
                    if(was!=is) {if(is) threats[side].insert({start,d}); else threats[side].erase({start,d});}
                }
                if(n[p]>=6) winner=p;
                if(n[0]+n[1]==0) windows.erase({start,d});
            }
            for(int o=0;o<11;++o) if(touched>>o&1) {
                const auto& change=pending[o];
                auto& item=candidates->get(c+axes[d]*(o-5));
                for(int side=0;side<2;++side) {
                    item.gain[side]+=change.gain[side];item.scalar[side]+=change.scalar[side];
                    item.attack[side]=(item.attack[side]&~change.clear[side])|change.set[side];
                }
                item.lines+=change.lines;
                for(int i=0;i<4;++i) item.setups[i]=int8_t(item.setups[i]+change.setups[i]);
            }
        }
    }
    void make(Cell c) {
        candidate_nearby(c,1);
        history.push_back({c,player,remaining,winner});
        cells.emplace(c,player);
        stones_hash^=mix(CellHash{}(c)^mix(player+991));
        update(c,player,1);
        nn_update(c,player,1);++stone_counts[player];
        if(--remaining==0) { player=1-player; remaining=2; }
    }
    void undo() {
        auto u=history.back(); history.pop_back();
        update(u.c,u.player,-1);
        nn_update(u.c,u.player,-1);--stone_counts[u.player];
        cells.erase(u.c);
        stones_hash^=mix(CellHash{}(u.c)^mix(u.player+991));
        player=u.player;remaining=u.remaining;winner=u.winner;
        candidate_nearby(u.c,-1);
    }
    // Moves to the position after `moves`, undoing and placing only what differs from this one. False, with the board
    // where it was, when one of them is not legal in its place.
    bool go(const std::vector<Cell>& moves) {
        size_t common=0;
        while(common<moves.size() && common<history.size() && history[common].c==moves[common]) ++common;
        std::vector<Cell> undone;
        for(size_t i=common;i<history.size();++i) undone.push_back(history[i].c);
        while(history.size()>common) undo();
        for(size_t i=common;i<moves.size();++i) {
            if(legal(moves[i])) {make(moves[i]);continue;}
            while(history.size()>common) undo();
            for(auto c:undone) make(c);
            return false;
        }
        return true;
    }
    std::array<Pressure,2> pressure(const Cell* changed=nullptr) const {
        std::array<Pressure,2> result;
        for(int p=0;p<2;++p) for(auto w:threats[p]) {
            if(changed) {
                const auto q=changed->q-w.start.q,r=changed->r-w.start.r;
                const auto along=w.axis==1?r:q;
                if((w.axis==0?r==0:w.axis==1?q==0:q+r==0) && along>=0 && along<6) continue;
            }
            const auto* data=windows.find(w);
            result[p].add(w,data->counts,data->empty);
        }
        return result;
    }
    static int initiative(int mover,int remaining,const std::array<Pressure,2>& attack,const std::array<int,2>& setups) {
        const int free=std::max(0,remaining-attack[1-mover].blocks());
        return std::min(free,setups[mover])*(weight[4]-weight[3])*(mover==0?1:-1);
    }
    int score(int p,bool normalize=true) const {
        int64_t residual=0;
        if(!model && normalize) {
            auto attack=pressure();
            residual=attack[1].excess()-attack[0].excess()+initiative(player,remaining,attack,threes);
        }
        if(model) residual=int64_t(std::clamp(model->value(inputs())*6000.0f,-1000000.0f,1000000.0f))*(player==0?1:-1);
        auto v=std::clamp<int64_t>(evaluation+learned_score+residual,-500000,500000);
        return int(p==0?v:-v);
    }
    // The legal moves in sorted order, each as `move(q, r)`.
    template<class Check,class Make> auto legal_moves(Check check,Make move) const {
        std::vector<decltype(move(int64_t(0),int64_t(0)))> result;
        check();
        if(winner>=0) return result;
        if(history.empty()) {result.push_back(move(0,0));return result;}
        constexpr int64_t limit=1000000000000LL;
        int64_t q0=limit,q1=-limit,r0=limit,r1=-limit;
        for(const auto& stone:history) {const Cell c=stone.c;check();q0=std::min(q0,c.q);q1=std::max(q1,c.q);r0=std::min(r0,c.r);r1=std::max(r1,c.r);}
        const int64_t width=q1-q0+17,height=r1-r0+17;
        if(width<=int64_t(1)<<22 && height<=int64_t(1)<<22 && width*height<=int64_t(1)<<22) {
            // A bit per cell of the stones' box plus radius 8, in rows of whole words by q: the sorted order.
            const size_t words=size_t(height+63)/64;
            std::vector<uint64_t> open(size_t(width)*words);
            for(const auto& stone:history) {
                const Cell c=stone.c;check();
                for(int q=-8;q<=8;++q) {
                    const int low=std::max(-8,-q-8),length=std::min(8,-q+8)-low+1;
                    const size_t from=size_t(c.r-r0+8+low),shift=from%64;
                    auto* row=open.data()+size_t(c.q-q0+8+q)*words+from/64;
                    const uint64_t run=(uint64_t(1)<<length)-1;
                    row[0]|=run<<shift;if(shift+length>64) row[1]|=run>>(64-shift);
                }
            }
            for(const auto& stone:history) {const auto r=size_t(stone.c.r-r0+8);open[size_t(stone.c.q-q0+8)*words+r/64]&=~(uint64_t(1)<<(r%64));}
            size_t count=0;for(auto word:open) count+=size_t(std::popcount(word));
            result.reserve(count);
            for(int64_t i=0;i<width;++i) {
                check();const int64_t q=q0-8+i;if(std::abs(q)>limit) continue;
                for(size_t w=0;w<words;++w) for(auto bits=open[size_t(i)*words+w];bits;) {
                    // Runs of neighbouring cells: adding its lowest bit carries through the first one.
                    const int from=std::countr_zero(bits),length=std::countr_one(bits>>from);
                    int64_t r=r0-8+int64_t(64*w)+from;const int64_t end=std::min(r+length,limit+1);
                    for(r=std::max(r,-limit);r<end;++r) result.push_back(move(q,r));
                    bits&=bits+(uint64_t(1)<<from);
                }
            }
            return result;
        }
        std::unordered_set<Cell,CellHash> out;
        for(auto [c,_]:cells) for(int q=-8;q<=8;++q) {
            check();
            for(int r=std::max(-8,-q-8);r<=std::min(8,-q+8);++r) {
                Cell p=c+Cell{q,r};
                if(at(p)<0 && std::abs(p.q)<=1000000000000LL && std::abs(p.r)<=1000000000000LL) out.insert(p);
            }
        }
        std::vector<Cell> found;found.reserve(out.size());
        size_t work=0;
        for(auto cell:out) {if(!(++work&255)) check();found.push_back(cell);}
        std::sort(found.begin(),found.end(),[&](Cell a,Cell z){if(!(++work&255)) check();return a<z;});
        check();result.reserve(found.size());
        for(auto cell:found) result.push_back(move(cell.q,cell.r));
        return result;
    }
    template<class Check> std::vector<Cell> legal_moves(Check check) const {return legal_moves(check,[](int64_t q,int64_t r){return Cell{q,r};});}
    std::vector<Cell> legal_moves() const {return legal_moves([]{});}
    std::vector<Cell> empty(Window w) const {
        std::vector<Cell> result;
        auto data=windows.find(w);
        for(unsigned gaps=data?data->empty:63;gaps;gaps&=gaps-1)
            result.push_back(w.start+axes[w.axis]*int(std::countr_zero(gaps)));
        return result;
    }
    std::vector<std::vector<Cell>> completions(int p,int stones=2) const {
        std::vector<std::vector<Cell>> out;
        for(auto w:threats[p]) {
            auto e=empty(w);
            if(!e.empty() && int(e.size())<=stones) out.push_back(std::move(e));
        }
        std::sort(out.begin(),out.end());
        out.erase(std::unique(out.begin(),out.end()),out.end());
        return out;
    }
    int gain(Cell c,int p) const {
        if(candidates) {
            auto data=candidates->find(c);
            return data?data->gain[p]:candidates->empty_gain[p];
        }
        int score=0;
        for(int d=0;d<3;++d) for(int k=0;k<6;++k) {
            auto data=windows.find({c+axes[d]*(-k),d});
            Counts n=data?data->counts:Counts{0,0};
            int pattern=data?data->pattern:0;
            score+=window_gain(n,pattern,k,p);
        }
        return score;
    }
    int covered_score(const std::array<Cell,2>& cover,int p) const {
        // Evaluate a compulsory complete defensive turn without touching the
        // board, candidate cache, or move history. Count shared windows once.
        auto contains=[](Window w,Cell c) {
            const auto q=c.q-w.start.q,r=c.r-w.start.r;
            const auto along=w.axis==1?r:q;
            return (w.axis==0?r==0:w.axis==1?q==0:q+r==0) && along>=0 && along<6;
        };
        int64_t total=evaluation+learned_score;
        auto setups=threes;
        std::array<Pressure,2> attack;
        for(int side=0;side<2;++side) for(auto w:threats[side]) {
            if(contains(w,cover[0]) || contains(w,cover[1])) continue;
            const auto* data=windows.find(w);
            attack[side].add(w,data->counts,data->empty);
        }
        for(int i=0;i<2;++i) for(int a=0;a<3;++a) for(int k=0;k<6;++k) {
            Window w{cover[i]+axes[a]*(-k),a};
            if(i && contains(w,cover[0])) continue;
            const auto* data=windows.find(w);
            Counts n=data?data->counts:Counts{};
            int pattern=data?data->pattern:0;
            unsigned gaps=data?data->empty:63;
            total-=value(n)+adjustment[pattern];
            for(int side=0;side<2;++side) if(n[side]==3 && !n[1-side]) --setups[side];
            for(auto c:cover) if(contains(w,c)) {
                int index=int(a==1?c.r-w.start.r:c.q-w.start.q);
                ++n[p];pattern+=(p+1)*powers[index];gaps&=~(1u<<index);
            }
            total+=value(n)+adjustment[pattern];
            for(int side=0;side<2;++side) {
                if(n[side]==3 && !n[1-side]) ++setups[side];
                if(!n[1-side]) attack[side].add(w,n,gaps);
            }
        }
        total+=attack[1].excess()-attack[0].excess()+initiative(1-p,2,attack,setups);
        int result=int(std::clamp<int64_t>(total,-500000,500000));
        return p==0?result:-result;
    }
    int placed_score(Cell c,int p,int* threats=nullptr,bool normalize=true,Pressure* resulting=nullptr) const {
        // Exact scalar evaluation after one empty cell is filled. Candidate
        // ranking need not update the board, feature counts or threat sets.
        if(candidates && !candidates->adjusted) {
            // Ordinary and proof ranking use the same scalar changes. Only
            // windows with at least three own stones can create new pressure.
            const auto* item=candidates->find(c);
            if(item) {
                int64_t total=evaluation+(p==0?item->scalar[p]:-item->scalar[p]);
                auto setups=threes;
                for(int side=0;side<2;++side) setups[side]+=item->setups[2*p+side];
                auto attack=normalize?pressure(&c):std::array<Pressure,2>{};
                for(unsigned bits=item->attack[p];bits;bits&=bits-1) {
                    int index=std::countr_zero(bits),axis=index/6,k=index%6;
                    Window w{c+axes[axis]*(-k),axis};
                    const auto* data=windows.find(w);auto n=data->counts;++n[p];
                    if(threats && n[p]==4) ++*threats;
                    if(normalize) attack[p].add(w,n,data->empty&~(1u<<k));
                }
                if(resulting) *resulting=attack[p];
                if(normalize) total+=attack[1].excess()-attack[0].excess()+
                    initiative(remaining==1?1-player:player,remaining==1?2:remaining-1,attack,setups);
                int result=int(std::clamp(total,int64_t(-500000),int64_t(500000)));
                return p==0?result:-result;
            }
        }
        int64_t score=evaluation+learned_score;
        auto attack=normalize?pressure(&c):std::array<Pressure,2>{};
        auto setups=threes;
        for(int a=0;a<3;++a) for(int k=0;k<6;++k) {
            auto data=windows.find({c+axes[a]*(-k),a});
            Counts n=data?data->counts:Counts{};
            int pattern=data?data->pattern:0;
            score-=value(n)+adjustment[pattern];
            for(int side=0;side<2;++side) if(n[side]==3 && !n[1-side]) --setups[side];
            ++n[p];
            for(int side=0;side<2;++side) if(n[side]==3 && !n[1-side]) ++setups[side];
            if(threats && n[p]==4 && !n[1-p]) ++*threats;
            score+=value(n)+adjustment[pattern+(p+1)*powers[k]];
            if(normalize && !n[1-p]) attack[p].add({c+axes[a]*(-k),a},n,(data?data->empty:63)&~(1u<<k));
        }
        if(resulting) *resulting=attack[p];
        if(!model && normalize) score+=attack[1].excess()-attack[0].excess()+
            initiative(remaining==1?1-player:player,remaining==1?2:remaining-1,attack,setups);
        int result=int(std::clamp(score,int64_t(-500000),int64_t(500000)));
        return p==0?result:-result;
    }
};
struct CandidateGuard {
    Board& b;CandidateCache cache;
    explicit CandidateGuard(Board& board):b(board) {
        if(b.model) return;
        cache.adjusted=std::any_of(b.adjustment.begin(),b.adjustment.end(),[](int n){return n!=0;});
        for(int p=0;p<2;++p) for(int k=0;k<6;++k) cache.empty_gain[p]+=3*b.window_gain({},0,k,p);
        cache.reserve(b.cells.size()*12+128);
        for(auto [c,p]:b.cells) {
            cache.get(c).occupied=true;
            for(int q=-2;q<=2;++q) for(int r=std::max(-2,-q-2);r<=std::min(2,-q+2);++r)
                ++cache.get(c+Cell{q,r}).nearby;
        }
        for(const auto& slot:b.windows.all()) if(slot.hash) {
            const auto& data=slot.data;
            for(unsigned gaps=data.empty;gaps;gaps&=gaps-1) {
                int j=std::countr_zero(gaps);
                auto& item=cache.get(slot.start+axes[slot.axis]*j);
                for(int p=0;p<2;++p) item.gain[p]+=b.window_gain(data.counts,data.pattern,j,p)-b.window_gain({},0,j,p);
                item.lines+=int(Board::promising(data.counts));
                const auto& score=placement_score(data.counts);
                for(int p=0;p<2;++p) {
                    item.scalar[p]+=score.scalar[p]-1;
                    if(data.counts[p]>=3 && !data.counts[1-p]) item.attack[p]|=uint32_t(1)<<(slot.axis*6+j);
                }
                for(int k=0;k<4;++k) item.setups[k]+=score.setups[k];
            }
        }
        b.candidates=&cache;
    }
    ~CandidateGuard(){b.candidates=nullptr;}
};
struct CandidatePause {
    Board& b;CandidateCache* saved;
    // Leaf tactics and scalar probes do not rank moves. Their make/undo must
    // finish before the parent's candidate cache is reattached.
    explicit CandidatePause(Board& board,bool pause=true):b(board),saved(b.candidates) {if(pause) b.candidates=nullptr;}
    ~CandidatePause(){b.candidates=saved;}
};
struct Restore {
    Board& b; size_t size;
    explicit Restore(Board& b):b(b),size(b.history.size()){}
    ~Restore(){ while(b.history.size()>size) b.undo(); }
};
struct Turn {
    std::array<Cell,2> cells{};
    int count=0,score=0;
    bool leaf_score_exact=false;
};
void apply(Board& b,const Turn& t) { for(int i=0;i<t.count && b.winner<0;++i) b.make(t.cells[i]); }
constexpr int mate=10000000;
struct Timeout {};
struct Entry { uint64_t key=0; Turn best; };
struct ForcingLine { Turn attack; std::vector<std::pair<Turn,int>> replies; };
struct WinningPlan {
    int attacker=-1;
    std::vector<std::pair<Cell,int>> position;
    std::vector<ForcingLine> proof;
};
// The player reconstructs its Board for each request in a persistent worker.
// Keep one exact strategy per calling thread, never heuristic position scores.
WinningPlan& winning_plan() {static thread_local WinningPlan plan;return plan;}
struct Search {
    Clock::time_point deadline;
    int width;
    uint64_t nodes=0;
    std::vector<Entry> tt, frozen_hints;
    bool inject_tt=false;
    std::vector<ForcingLine> proof;
    Clock::time_point proof_deadline;
    int proof_nodes=0,proof_limit=512;
    bool positional_proposals=true;
    Clock::duration proof_screen;
    Search(int ms,int width,bool inject=false):deadline(Clock::now()+std::chrono::milliseconds(ms)),width(width),tt(inject?1<<16:0),inject_tt(inject),proof_screen(std::chrono::milliseconds(ms)/50){}
    void check() const { if(Clock::now()>=deadline) throw Timeout{}; }
    Turn immediate(Board& b) {
        auto completions=b.completions(b.player,b.remaining);
        std::stable_sort(completions.begin(),completions.end(),[](const auto& a,const auto& z){return a.size()<z.size();});
        for(const auto& e:completions) {
            CandidatePause pause(b);Restore restore(b);
            Turn t;
            for(auto c:e) { if(!b.legal(c)) break; t.cells[t.count++]=c;b.make(c);if(b.winner>=0) return t; }
        }
        return {};
    }
    using RankedCells=std::vector<std::pair<int,Cell>>;
    static RankedCells candidate_scores(Board& b) {
        if(b.candidates) {
            RankedCells ranked;
            ranked.reserve(b.candidates->count);
            for(const auto& slot:b.candidates->slots) {
                const auto& c=slot.cell;const auto& item=slot.data;
                if(!item.occupied && (item.nearby || item.lines) && std::abs(c.q)<=1000000000000LL && std::abs(c.r)<=1000000000000LL)
                    ranked.emplace_back(item.gain[b.player],c);
            }
            return ranked;
        }
        std::unordered_set<Cell,CellHash> set;
        for(auto [c,_]:b.cells) {
            for(int q=-2;q<=2;++q) for(int r=std::max(-2,-q-2);r<=std::min(2,-q+2);++r)
                if(b.at(c+Cell{q,r})<0) set.insert(c+Cell{q,r});
        }
        // Include every empty cell of a promising line, even far from the last move.
        for(const auto& slot:b.windows.all()) if(slot.hash) {
            const auto& data=slot.data;
            if((data.counts[0]>=2 && !data.counts[1]) || (data.counts[1]>=2 && !data.counts[0]))
                for(auto c:b.empty(slot.key())) set.insert(c);
        }
        RankedCells ranked;
        // Every candidate is empty and within five cells of an occupied cell.
        // Only the coordinate representation limit needs checking here.
        ranked.reserve(set.size());
        if(b.model) {
            auto shared=b.rank_context();
            for(auto c:set) if(std::abs(c.q)<=1000000000000LL && std::abs(c.r)<=1000000000000LL)
                ranked.emplace_back(b.gain(c,b.player)+int(std::clamp(b.rank(c,shared)*6000.0f,-1000000.0f,1000000.0f)),c);
        } else {
            for(auto c:set) if(std::abs(c.q)<=1000000000000LL && std::abs(c.r)<=1000000000000LL)
                ranked.emplace_back(b.gain(c,b.player),c);
        }
        return ranked;
    }
    static std::vector<Cell> select_candidates(Board& b,RankedCells ranked,int limit) {
        const auto better=[](const auto& a,const auto& z){ return a.first!=z.first ? a.first>z.first : a.second<z.second; };
        const auto count=std::min(ranked.size(),size_t(limit));
        std::partial_sort(ranked.begin(),ranked.begin()+count,ranked.end(),better);
        ranked.resize(count);
        std::vector<Cell> out;
        for(int i=0;i<std::min(limit,int(ranked.size()));++i) out.push_back(ranked[i].second);
        return with_tactics(b,std::move(out));
    }
    static std::vector<Cell> with_tactics(const Board& b,std::vector<Cell> out) {
        // Tactical cells cannot be removed by ordinary move ordering.
        for(int p=0;p<2;++p) for(auto& e:b.completions(p)) for(auto c:e)
            if(std::find(out.begin(),out.end(),c)==out.end() && b.legal(c)) out.push_back(c);
        return out;
    }
    // The cells select_candidates would return from candidate_scores. Offensive
    // ranking scores 4*own-3*opponent gain. With the search cache, a bounded
    // sorted list replaces ranking every cached cell.
    static std::vector<Cell> best_candidates(Board& b,int limit,bool offensive=false) {
        if(!b.candidates) {
            auto ranked=candidate_scores(b);
            if(offensive) for(auto& [score,c]:ranked) score=4*score-3*b.gain(c,1-b.player);
            return select_candidates(b,std::move(ranked),limit);
        }
        const auto better=[](const auto& a,const auto& z){ return a.first!=z.first ? a.first>z.first : a.second<z.second; };
        RankedCells top;top.reserve(limit+1);
        for(const auto& slot:b.candidates->slots) {
            const auto& c=slot.cell;const auto& item=slot.data;
            if(item.occupied || !(item.nearby || item.lines) || std::abs(c.q)>1000000000000LL || std::abs(c.r)>1000000000000LL) continue;
            const std::pair<int,Cell> entry{offensive?4*item.gain[b.player]-3*item.gain[1-b.player]:item.gain[b.player],c};
            if(int(top.size())==limit && !better(entry,top.back())) continue;
            top.insert(std::upper_bound(top.begin(),top.end(),entry,better),entry);
            if(int(top.size())>limit) top.pop_back();
        }
        std::vector<Cell> out;out.reserve(top.size());
        for(const auto& entry:top) out.push_back(entry.second);
        return with_tactics(b,std::move(out));
    }
    static std::vector<Cell> candidates(Board& b,int limit) {
        if(b.cells.empty()) return {{0,0}};
        return best_candidates(b,limit);
    }
    static bool candidate_cell(const Board& b,Cell c) {
        for(int q=-2;q<=2;++q) for(int r=std::max(-2,-q-2);r<=std::min(2,-q+2);++r)
            if(b.at(c+Cell{q,r})>=0) return true;
        for(int a=0;a<3;++a) for(int k=0;k<6;++k) {
            auto data=b.windows.find({c+axes[a]*(-k),a});
            if(data && ((data->counts[0]>=2 && !data->counts[1]) || (data->counts[1]>=2 && !data->counts[0]))) return true;
        }
        return false;
    }
    static RankedCells following_scores(Board& b,const RankedCells& base,Cell first) {
        // Only the 18 windows through the first stone changed. Keep all other
        // scalar rankings and discover only the newly reachable candidates.
        RankedCells ranked;ranked.reserve(base.size()+48);
        for(const auto& [score,c]:base) if(!(c==first)) {
            auto q=c.q-first.q,r=c.r-first.r;
            bool changed=(q==0 || r==0 || q+r==0) && std::max(std::abs(q),std::abs(r))<=5;
            // A blocked line can stop admitting a distant empty endpoint.
            if(changed && std::max(std::abs(q),std::abs(r))>2 && !candidate_cell(b,c)) continue;
            ranked.emplace_back(changed?b.gain(c,b.player):score,c);
        }
        std::vector<Cell> added;
        for(int q=-2;q<=2;++q) for(int r=std::max(-2,-q-2);r<=std::min(2,-q+2);++r)
            added.push_back(first+Cell{q,r});
        for(int a=0;a<3;++a) for(int k=0;k<6;++k) {
            Window w{first+axes[a]*(-k),a};auto data=b.windows.find(w);
            if(data && ((data->counts[0]>=2 && !data->counts[1]) || (data->counts[1]>=2 && !data->counts[0])))
                for(auto c:b.empty(w)) added.push_back(c);
        }
        std::sort(added.begin(),added.end());added.erase(std::unique(added.begin(),added.end()),added.end());
        for(auto c:added) {
            if(b.at(c)>=0 || std::abs(c.q)>1000000000000LL || std::abs(c.r)>1000000000000LL) continue;
            auto found=std::lower_bound(base.begin(),base.end(),c,[](const auto& a,Cell z){return a.second<z;});
            if(found==base.end() || !(found->second==c)) ranked.emplace_back(b.gain(c,b.player),c);
        }
        return ranked;
    }
    void covers(const std::vector<std::vector<Cell>>& threats,std::vector<Cell>& selected,
                int remaining,std::vector<std::vector<Cell>>& out) {
        for(const auto& e:threats) {
            bool hit=false;
            for(auto c:e) if(std::find(selected.begin(),selected.end(),c)!=selected.end()) hit=true;
            if(hit) continue;
            if(!remaining) return;
            for(auto c:e) { selected.push_back(c);covers(threats,selected,remaining-1,out);selected.pop_back(); }
            return;
        }
        out.push_back(selected);
    }
    bool cover_exists(const std::vector<std::vector<Cell>>& threats,std::array<Cell,2>& selected,
                      int used,int remaining) const {
        for(const auto& completion:threats) {
            bool hit=false;
            for(auto cell:completion) for(int i=0;i<std::min(used,2);++i) if(selected[i]==cell) hit=true;
            if(hit) continue;
            if(remaining<=0 || used>=2) return false;
            for(auto cell:completion) {
                selected[used]=cell;
                if(cover_exists(threats,selected,used+1,remaining-1)) return true;
            }
            return false;
        }
        // A spare placement may be anywhere legal. Its strategic value is
        // unknown; existence of a cover is never treated as a forced win.
        return true;
    }
    bool unavoidable_loss(const Board& b) const {
        if(b.threats[1-b.player].empty()) return false;
        auto threats=b.completions(1-b.player);
        std::erase_if(threats,[&](const auto& completion) {
            return !std::all_of(completion.begin(),completion.end(),[&](Cell c){return b.legal(c);});
        });
        std::array<Cell,2> selected{};
        return !cover_exists(threats,selected,0,b.remaining);
    }
    std::vector<Turn> turns(Board& b,bool timed=true,Turn hint={},bool forcing=false,const Cell* first_only=nullptr,std::unordered_set<uint64_t>* seen_turns=nullptr,int cutoff=mate+1,bool settle=false) {
        Turn win=immediate(b); if(win.count) {win.score=mate;return {win};}
        int side=b.player;
        auto constraints=b.completions(1-side);
        std::vector<Turn> result;bool cut=false;
        std::unordered_set<uint64_t> local_seen;
        auto& seen=seen_turns?*seen_turns:local_seen;
        auto add=[&](Turn t,bool mandatory=false) {
            if(t.count<1 || t.count>2 || t.count>b.remaining) return;
            CandidatePause pause(b);Restore restore(b);
            for(int i=0;i<t.count;++i) {
                if(!b.legal(t.cells[i])) return;
                b.make(t.cells[i]);
                if(b.winner>=0) {t.count=i+1;break;}
            }
            if(b.winner<0 && b.player==side) return;
            if(mandatory && b.winner<0 && !b.completions(1-side).empty()) return;
            if(!seen.insert(b.hash()).second) return;
            t.score=b.winner==side?mate:b.score(side,!forcing && positional_proposals);
            // Every immediate opponent completion must be covered.
            if(b.winner<0 && !b.completions(1-side).empty()) t.score=-mate;
            if(settle && t.score>-mate && t.score<mate) t.score=-leaf_value(b);
            t.leaf_score_exact=settle || (t.score>-mate && t.score<mate && b.threats[side].size()<2);
            result.push_back(t);
            if(t.score>=cutoff) {result={t};cut=true;}
        };
        // Validate both placements in order before reserving a slot. A defensive
        // hint must cover every immediate threat; own wins were handled above.
        add(hint,!constraints.empty());
        if(cut) return result;
        const bool pinned=!result.empty();
        RankedCells base;
        // Without the search cache, following scores update base in coordinate order.
        if(!b.model && b.remaining==2 && !b.candidates) {
            base=candidate_scores(b);
            std::sort(base.begin(),base.end(),[](const auto& a,const auto& z){return a.second<z.second;});
        }
        auto follow=[&](Cell first,int limit) {
            Restore restore(b);b.make(first);
            // A mandatory first-stone block can leave the attack to the second.
            if(forcing && constraints.empty()) {
                bool attack=false;
                for(int a=0;a<3;++a) for(int j=0;j<6;++j) {
                    auto data=b.windows.find({first+axes[a]*(-j),a});
                    if(data && data->counts[side]>=3 && !data->counts[1-side]) attack=true;
                }
                if(!attack) return;
            }
            auto seconds=b.model || b.candidates?candidates(b,limit):select_candidates(b,following_scores(b,base,first),limit);
            if(b.model) {
                b.undo();
                for(auto c:seconds) add({{first,c},2,0});
                return;
            }
            std::vector<Cell> prepare;
            if(forcing && constraints.empty()) for(auto w:b.threats[side]) {
                auto q=first.q-w.start.q,r=first.r-w.start.r;
                auto along=w.axis==1?r:q;
                if((w.axis==0?r!=0:w.axis==1?q!=0:q+r!=0) || along<0 || along>5) continue;
                for(int j=0;j<6;++j) {
                    Cell stone=w.start+axes[w.axis]*j;
                    if(b.at(stone)!=side) continue;
                    for(auto d:axes) for(int sign:{-1,1}) {
                        Cell c=stone+d*sign;auto x=c.q-first.q,y=c.r-first.r;
                        if((w.axis==0?y==0:w.axis==1?x==0:x+y==0) || b.at(c)>=0 ||
                           std::abs(c.q)>1000000000000LL || std::abs(c.r)>1000000000000LL) continue;
                        prepare.push_back(c);
                    }
                }
            }
            std::sort(prepare.begin(),prepare.end());prepare.erase(std::unique(prepare.begin(),prepare.end()),prepare.end());
            for(auto c:prepare) if(std::find(seconds.begin(),seconds.end(),c)==seconds.end()) seconds.push_back(c);
            for(auto c:seconds) {
                if(forcing) {
                    if(timed && Clock::now()>=proof_deadline) throw Timeout{};
                    CandidatePause pause(b);Restore second(b);b.make(c);
                    std::vector<Turn> replies;
                    if(b.winner!=side && !forced_replies(b,side,replies)) continue;
                }
                // Immediate wins were returned above. These two placements
                // cannot make a new opponent threat; they only cover old ones.
                // Deduplicate using the same final-position hash as add().
                auto key=b.stones_hash^mix(CellHash{}(c)^mix(side+991))^mix(100+(1-side)*3+2)^mix(199);
                if(!seen.insert(key).second) continue;
                int threats=int(b.threats[side].size());
                Pressure resulting;
                int score=b.placed_score(c,side,&threats,!forcing && positional_proposals,&resulting);
                for(const auto& threat:constraints)
                    if(std::find(threat.begin(),threat.end(),first)==threat.end() &&
                       std::find(threat.begin(),threat.end(),c)==threat.end()) {score=-mate;break;}
                if(forcing && score>-mate && std::binary_search(prepare.begin(),prepare.end(),c)) score+=500000;
                if(settle && score>-mate && resulting.blocks()==2) {
                    CandidatePause pause(b);Restore restore_second(b);b.make(c);
                    score=-leaf_value(b);
                }
                Turn t{{first,c},2,score,settle || (!forcing && score>-mate && threats<2)};
                result.push_back(t);
                if(score>=cutoff) {result={t};cut=true;return;}
            }
        };
        if(!constraints.empty()) {
            std::vector<std::vector<Cell>> defenses;std::vector<Cell> selected;
            covers(constraints,selected,b.remaining,defenses);
            for(auto cover:defenses) {
                if(timed) check();
                if(int(cover.size())==b.remaining) {
                    Turn t; t.count=int(cover.size());std::copy(cover.begin(),cover.end(),t.cells.begin());add(t);
                    if(t.count==2) {std::swap(t.cells[0],t.cells[1]);add(t);}
                } else {
                    if(!b.legal(cover[0])) continue;
                    follow(cover[0],width);
                }
                if(cut) return result;
            }
            if(!result.empty()) {std::sort(result.begin()+int(pinned),result.end(),[](const Turn& a,const Turn& z){return a.score>z.score;});return result;}
        }
        auto firsts=first_only?std::vector<Cell>{*first_only}:base.empty()?candidates(b,width):select_candidates(b,base,width);
        for(auto a:firsts) {
            if(timed) check();
            if(b.remaining==1) {add({{a,{}},1,0});if(cut) return result;continue;}
            follow(a,std::max(6,width/2));
            if(cut) return result;
        }
        std::stable_sort(result.begin()+int(pinned),result.end(),[](const Turn& a,const Turn& z){return a.score>z.score;});
        if(!forcing && int(result.size())>width*2) result.resize(width*2);
        return result;
    }
    bool forced_replies(Board& b,int attacker,std::vector<Turn>& out) {
        if(immediate(b).count) return false;
        auto threats=b.completions(attacker);
        std::erase_if(threats,[&](const auto& e) {
            return !std::all_of(e.begin(),e.end(),[&](Cell c){return b.legal(c);});
        });
        if(threats.empty()) return false;
        std::vector<std::vector<Cell>> defenses;std::vector<Cell> selected;
        covers(threats,selected,b.remaining,defenses);
        for(auto& defense:defenses) {
            if(int(defense.size())<b.remaining) return false;
            std::sort(defense.begin(),defense.end());
        }
        std::sort(defenses.begin(),defenses.end());
        defenses.erase(std::unique(defenses.begin(),defenses.end()),defenses.end());
        for(const auto& d:defenses) {
            Turn t;t.count=int(d.size());std::copy(d.begin(),d.end(),t.cells.begin());out.push_back(t);
        }
        return true;
    }
    int prove(Board& b,int depth) {
        if(++proof_nodes>proof_limit || Clock::now()>=proof_deadline) throw Timeout{};
        ++nodes;const int attacker=b.player;
        auto win=immediate(b);
        if(win.count) {proof.push_back({win,{}});return int(proof.size())-1;}
        if(!depth) return -1;
        const auto mark=proof.size();
        const bool constrained=!b.completions(1-attacker).empty();
        // Reversing a pair in another first-stone batch is the same attack.
        std::unordered_set<uint64_t> generated;
        // Continuous attacks need offensive candidates: cancel the defensive
        // three-quarter term shared by the two cached scalar rankings.
        auto firsts=constrained?std::vector<Cell>{{}}:best_candidates(b,width,true);
        for(auto first:firsts) for(const auto& attack:turns(b,true,{},true,constrained?nullptr:&first,&generated)) {
            if(Clock::now()>=proof_deadline) throw Timeout{};
            Restore restore(b);apply(b,attack);
            std::vector<Turn> replies;
            if(b.winner!=attacker && !forced_replies(b,attacker,replies)) continue;
            // A continuation found against a stronger defense is more likely
            // to survive the other replies when replayed below.
            if(depth>1 && replies.size()>1) {
                int defender=b.player;
                for(auto& reply:replies) {
                    if(Clock::now()>=proof_deadline) throw Timeout{};
                    CandidatePause pause(b);Restore order(b);b.make(reply.cells[0]);
                    reply.score=reply.count==2?b.placed_score(reply.cells[1],defender,nullptr,false):b.score(defender,false);
                }
                std::stable_sort(replies.begin(),replies.end(),[](const Turn& a,const Turn& z){return a.score>z.score;});
            }
            ForcingLine line{attack,{}};bool won=true;
            for(const auto& defense:replies) {
                Restore reply(b);apply(b,defense);
                // Recheck a winning continuation against this defense before searching it again.
                int child=line.replies.empty()?-1:line.replies.back().second;
                if(child<0 || !replay(b,child)) child=prove(b,depth-1);
                if(child<0) {won=false;break;}
                line.replies.emplace_back(defense,child);
            }
            if(won) {proof.push_back(std::move(line));return int(proof.size())-1;}
            proof.resize(mark);
        }
        return -1;
    }
    int probe(Board& b,int depth) {
        const auto mark=proof.size();const int limit=proof_limit;
        if(depth>1) {
            const auto end=proof_deadline,now=Clock::now();
            proof_deadline=now+(end-now)/2;
            int found=-1;
            // Find short continuations before longer alternatives can consume
            // the budget, including after the opponent follows a known proof.
            for(int d=1;d<std::min(4,depth);++d) {
                proof_limit=std::min(limit,64*d);proof_nodes=0;
                try {found=prove(b,d);} catch(const Timeout&) {}
                if(found>=0) break;
                proof.resize(mark);
                if(Clock::now()>=proof_deadline) break;
            }
            proof_limit=limit;proof_deadline=end;
            if(found>=0) return found;
            if(Clock::now()>=proof_deadline) return -1;
        }
        proof_nodes=0;
        return prove(b,depth);
    }
    bool replay(Board& b,int index,std::unordered_set<Cell,CellHash>* support=nullptr) {
        if(Clock::now()>=proof_deadline) throw Timeout{};
        check();++nodes;const int attacker=b.player;
        struct RestoreCache {
            Board& b;CandidateCache* cache;
            ~RestoreCache(){b.candidates=cache;}
        } restore_cache{b,b.candidates};
        b.candidates=nullptr;
        const auto& line=proof[index];Restore restore(b);
        if(line.attack.count>b.remaining) return false;
        if(support) for(int j=0;j<line.attack.count;++j) support->insert(line.attack.cells[j]);
        for(int j=0;j<line.attack.count;++j) {
            if(!b.legal(line.attack.cells[j])) return false;
            b.make(line.attack.cells[j]);if(b.winner>=0) return b.winner==attacker;
        }
        if(b.player==attacker) return false;
        // An extra defender stone can alter this strategy only by occupying a
        // played cell, blocking an attacking completion, or creating a defending
        // completion. Three defending stones plus the extra stone can win in two.
        size_t support_slots=0;
        if(support) for(const auto& slot:b.windows.all()) {
            if(!(++support_slots&255)) {check();if(Clock::now()>=proof_deadline) throw Timeout{};}
            if(!slot.hash) continue;
            auto n=slot.data.counts;
            if((!n[1-attacker] && n[attacker]>=4) || (!n[attacker] && n[1-attacker]>=3))
                for(auto c:b.empty(slot.key())) support->insert(c);
        }
        std::vector<Turn> replies;
        if(!forced_replies(b,attacker,replies)) return false;
        for(const auto& defense:replies) {
            auto found=std::find_if(line.replies.begin(),line.replies.end(),[&](const auto& r) {
                return defense.count==r.first.count && defense.cells==r.first.cells;
            });
            if(found==line.replies.end()) return false;
            Restore reply(b);apply(b,defense);
            if(!replay(b,found->second,support)) return false;
        }
        return true;
    }
    int free_attack(Board& b,const Turn& attack,int depth) {
        auto bounded=[&]{check();if(Clock::now()>=proof_deadline) throw Timeout{};};
        const auto mark=proof.size();Restore position(b);const int attacker=b.player;
        apply(b,attack);if(b.winner>=0 || b.player==attacker || immediate(b).count) return -1;
        auto threats=b.completions(attacker);
        std::erase_if(threats,[&](const auto& threat) {
            return !std::all_of(threat.begin(),threat.end(),[&](Cell cell){return b.legal(cell);});
        });
        if(threats.empty()) return -1;
        std::vector<std::vector<Cell>> defenses;std::vector<Cell> selected;
        covers(threats,selected,b.remaining,defenses);
        if(std::none_of(defenses.begin(),defenses.end(),[](const auto& d){return d.size()==1;})) return -1;
        // Prove the attack with each mandatory block and a passed spare stone.
        // Fillers outside the strategy's support leave every tactical test intact.
        // All other legal fillers are checked individually below.
        struct Supported {Cell block;int child;std::unordered_set<Cell,CellHash> cells;};
        std::vector<Supported> supported;
        for(const auto& cover:defenses) if(cover.size()==1) {
            Restore block(b);b.make(cover[0]);
            struct Phase {Board& b;int player,remaining;~Phase(){b.player=player;b.remaining=remaining;}} phase{b,b.player,b.remaining};
            b.player=attacker;b.remaining=2;
            // Reject unpromising attacks cheaply inside the existing root budget.
            const auto end=proof_deadline;const int limit=proof_limit;
            proof_deadline=std::min(end,Clock::now()+proof_screen);
            proof_limit=std::min(limit,proof_nodes+32);int child=-1;
            try {child=prove(b,depth);} catch(const Timeout&) {}
            proof_deadline=end;proof_limit=limit;
            if(child<0) {proof.resize(mark);return -1;}
            Supported item{cover[0],child,{}};
            if(!replay(b,child,&item.cells)) {proof.resize(mark);return -1;}
            supported.push_back(std::move(item));
        }
        std::vector<Turn> replies;
        for(const auto& cover:defenses) {
            bounded();
            if(cover.size()==2) {replies.push_back({{cover[0],cover[1]},2,0});continue;}
            CandidatePause pause(b);Restore first(b);b.make(cover[0]);
            for(auto cell:b.legal_moves(bounded)) {bounded();replies.push_back({{cover[0],cell},2,0});}
        }
        auto key=[](const Turn& t)->std::pair<Cell,Cell>{return std::minmax(t.cells[0],t.cells[1]);};
        size_t work=0;
        auto sorting=[&]{if(!(++work&255)) bounded();};
        std::sort(replies.begin(),replies.end(),[&](const Turn& a,const Turn& z){sorting();return key(a)<key(z);});
        replies.erase(std::unique(replies.begin(),replies.end(),[&](const Turn& a,const Turn& z){sorting();return key(a)==key(z);}),replies.end());
        for(auto& reply:replies) {
            check();if(Clock::now()>=proof_deadline) throw Timeout{};
            CandidatePause pause(b);Restore order(b);const int defender=b.player;
            b.make(reply.cells[0]);reply.score=b.placed_score(reply.cells[1],defender,nullptr,false);
        }
        std::stable_sort(replies.begin(),replies.end(),[&](const Turn& a,const Turn& z){sorting();return a.score>z.score;});
        ForcingLine line{attack,{}};std::vector<int> strategies;
        for(const auto& defense:replies) {
            check();if(Clock::now()>=proof_deadline) throw Timeout{};
            int child=-1;
            for(const auto& item:supported) {
                int index=defense.cells[0]==item.block?1:defense.cells[1]==item.block?0:-1;
                if(index>=0 && !item.cells.contains(defense.cells[index])) {child=item.child;break;}
            }
            if(child<0) {
                Restore answer(b);apply(b,defense);
                for(auto it=strategies.rbegin();it!=strategies.rend();++it)
                    if(replay(b,*it)) {child=*it;break;}
                if(child<0) child=prove(b,depth);
                if(child<0) {proof.resize(mark);return -1;}
            }
            if(std::find(strategies.begin(),strategies.end(),child)==strategies.end()) strategies.push_back(child);
            line.replies.emplace_back(defense,child);
        }
        proof.push_back(std::move(line));return int(proof.size())-1;
    }
    int resume(Board& b,const WinningPlan& plan) {
        if(plan.proof.empty() || plan.attacker!=b.player || plan.position.size()>b.cells.size()) return -1;
        for(const auto& [cell,player]:plan.position) if(b.at(cell)!=player) return -1;
        // Stateless callers can reconstruct a different placement order.
        // Recheck the stored strategies on the actual board instead of
        // inferring a chronology from its stones.
        proof=plan.proof;
        for(int index=int(proof.size())-1;index>=0;--index) if(replay(b,index)) {
            // Children precede their parents, so this prefix keeps their indices.
            proof.resize(index+1);return index;
        }
        proof.clear();return -1;
    }
    void remember(const Board& b,int root,WinningPlan& plan) const {
        size_t bytes=b.history.size()*sizeof(std::pair<Cell,int>)+(root+1)*sizeof(ForcingLine);
        for(int i=0;i<=root;++i) bytes+=proof[i].replies.size()*sizeof(std::pair<Turn,int>);
        if(bytes>256*1024) return;
        WinningPlan next;next.attacker=b.player;
        next.position.reserve(b.history.size());
        for(const auto& step:b.history) next.position.emplace_back(step.c,step.player);
        next.proof.assign(proof.begin(),proof.begin()+root+1);
        plan=std::move(next);
    }
    bool forcing_material(const Board& b,int player) const {
        // Two placements can turn two stones into a forcing four. Requiring
        // three stones can discard a previously proven winning continuation.
        for(const auto& slot:b.windows.all())
            if(slot.hash && !slot.data.counts[1-player] && slot.data.counts[player]>=2) return true;
        return false;
    }
    int leaf_value(Board& b) {
        // A mandatory two-stone cover is a complete reply. Score its resulting
        // position directly; leave choices with a free placement to search.
        if(b.model || b.remaining!=2 || b.threats[1-b.player].empty())
            return unavoidable_loss(b)?-mate:b.score(b.player);
        auto threats=b.completions(1-b.player);
        std::erase_if(threats,[&](const auto& e) {
            return !std::all_of(e.begin(),e.end(),[&](Cell c){return b.legal(c);});
        });
        std::vector<std::vector<Cell>> defenses;std::vector<Cell> selected;
        covers(threats,selected,2,defenses);
        if(defenses.empty()) return -mate;
        for(auto& defense:defenses) {
            if(defense.size()<2) return b.score(b.player);
            std::sort(defense.begin(),defense.end());
        }
        std::sort(defenses.begin(),defenses.end());
        defenses.erase(std::unique(defenses.begin(),defenses.end()),defenses.end());
        int best=-mate;
        for(const auto& defense:defenses) {
            check();best=std::max(best,b.covered_score({defense[0],defense[1]},b.player));
        }
        return best;
    }
    int negamax(Board& b,int depth,int alpha,int beta) {
        ++nodes;check();
        if(b.winner>=0) return b.winner==b.player?mate:-mate;
        if(immediate(b).count) return mate;
        if(depth<=0) return leaf_value(b);
        Turn hint{};
        if(inject_tt) {
            uint64_t key=b.hash();const auto& entry=frozen_hints[key&(frozen_hints.size()-1)];
            if(entry.key==key) hint=entry.best;
        }
        const bool leaf=!b.model && !inject_tt && depth==1;
        auto moves=turns(b,true,hint,false,nullptr,nullptr,leaf?beta:mate+1,leaf);
        // Final-layer generation settles mandatory replies before ranking.
        // Its scores are the leaf values, so a generated beta cutoff remains
        // valid even when a later, higher-scoring move replaces that candidate.
        if(leaf && !moves.empty() && moves.front().score>=beta) {++nodes;return moves.front().score;}
        if(moves.empty()) return b.score(b.player);
        int best=-mate-1;Turn best_turn=moves.front();bool first=true;
        for(const auto& t:moves) {
            int score;
            if(!b.model && depth==1 && t.leaf_score_exact) {
                // Generation evaluated this leaf. Unsettled root proposals
                // reach here only when a single window needs at most one block.
                ++nodes;check();score=t.score;
            } else {
                CandidatePause pause(b,depth==1);Restore restore(b);int side=b.player;apply(b,t);
                if(b.winner==side) score=mate;
                else if(first) score=-negamax(b,depth-1,-beta,-alpha);
                else {
                    score=-negamax(b,depth-1,-alpha-1,-alpha);
                    if(score>alpha && score<beta) score=-negamax(b,depth-1,-beta,-alpha);
                }
            }
            first=false;
            if(score>best) {best=score;best_turn=t;}
            alpha=std::max(alpha,score);if(alpha>=beta) break;
        }
        if(inject_tt) {uint64_t key=b.hash();tt[key&(tt.size()-1)]={key,best_turn};}
        return best;
    }
    std::vector<Turn> diversify(Board& b,std::vector<Turn> base,int seconds,int cap,bool timed=true) {
        // Existing tactical branches and all selected baseline turns survive.
        if(!seconds || int(base.size())>=cap || b.remaining!=2 || immediate(b).count ||
            !b.completions(1-b.player).empty()) return base;
        struct Alternative {int priority,first,second;Turn turn;};
        std::vector<Alternative> alternatives;
        auto firsts=candidates(b,width);
        for(int i=0;i<int(firsts.size());++i) {
            if(timed) check();
            Restore restore(b);b.make(firsts[i]);
            auto following=candidates(b,seconds);
            for(int j=0;j<int(following.size());++j)
                alternatives.push_back({(i+1)*(j+1),i,j,{{firsts[i],following[j]},2,0}});
        }
        // Rank-product admission gives low-ranked conditional replies to strong
        // first placements a chance without another global static-score cut.
        std::sort(alternatives.begin(),alternatives.end(),[](const auto& a,const auto& z) {
            if(a.priority!=z.priority) return a.priority<z.priority;
            if(a.first!=z.first) return a.first<z.first;
            return a.second<z.second;
        });
        std::unordered_set<uint64_t> seen;
        for(const auto& t:base) {Restore restore(b);apply(b,t);seen.insert(b.hash());}
        int side=b.player;
        for(auto& alternative:alternatives) {
            if(timed) check();
            if(int(base.size())>=cap) break;
            auto t=alternative.turn;Restore restore(b);
            bool valid=true;
            for(int i=0;i<t.count;++i) {
                if(!b.legal(t.cells[i])) {valid=false;break;}
                b.make(t.cells[i]);if(b.winner>=0) {t.count=i+1;break;}
            }
            if(!valid || (b.winner<0 && b.player==side) || !seen.insert(b.hash()).second) continue;
            t.score=b.winner==side?mate:b.score(side,positional_proposals);
            if(b.winner<0 && !b.completions(1-side).empty()) t.score=-mate;
            base.push_back(t);
        }
        std::stable_sort(base.begin(),base.end(),[](const auto& a,const auto& z){return a.score>z.score;});
        return base;
    }
    HxResult run(Board& b,int max_depth,int root_seconds=0,int root_turns=0,WinningPlan* plan=nullptr) {
        auto start=Clock::now();CandidateGuard candidate_cache(b);DenseWindows dense_windows(b.windows,!b.model);Restore restore(b);HxResult output{};
        if(b.winner>=0) return output;
        Turn chosen=immediate(b);
        if(chosen.count) {chosen.score=mate;output.depth=1;}
        else {
            // Always have a legal answer even when a tiny budget expires in generation.
            auto moves=candidates(b,1);
            if(moves.empty()) return output;
            chosen.cells[0]=moves.front();chosen.count=1;
            std::vector<std::vector<Cell>> defenses;std::vector<Cell> selected;
            auto constraints=b.completions(1-b.player);
            covers(constraints,selected,b.remaining,defenses);
            if(!constraints.empty() && !defenses.empty()) {
                auto cover=defenses.front();
                chosen.count=int(cover.size());
                std::copy(cover.begin(),cover.end(),chosen.cells.begin());
            }
            {Restore fallback(b);int side=b.player;b.make(chosen.cells[0]);
                if(b.player==side && b.winner<0) {
                    if(chosen.count<2) {auto second=candidates(b,1);chosen.cells[1]=second.front();chosen.count=2;}
                    b.make(chosen.cells[1]);
                }
                chosen.score=b.winner==side?mate:b.score(side);
                if(b.winner<0 && !b.completions(1-side).empty()) chosen.score=-mate;
            }
            try {
                auto roots=turns(b);
                if(!roots.empty()) chosen=roots.front();
                if(root_seconds) roots=diversify(b,std::move(roots),root_seconds,root_turns);
                const auto allowance=deadline-start;
                auto refutation_left=allowance*3/10;
                std::vector<Turn> probed,unsettled;
                if(!b.model) {
                    proof_deadline=std::min(deadline,Clock::now()+allowance*3/10);proof_nodes=0;
                    int own=-1;
                    try {
                        if(plan) own=resume(b,*plan);
                        if(own<0 && forcing_material(b,b.player)) {
                            for(size_t i=0;i<std::min<size_t>(2,roots.size()) && own<0;++i) {
                                proof_nodes=0;own=free_attack(b,roots[i],std::min(6,max_depth/2));
                            }
                            if(own<0) own=probe(b,std::min(6,max_depth/2));
                        }
                    } catch(const Timeout&) {}
                    if(own>=0) {
                        chosen=proof[own].attack;chosen.score=mate;output.depth=1;
                        if(plan) remember(b,own,*plan);
                        roots.clear();max_depth=0;
                    } else proof.clear();
                }
                // Ask whether the opponent has a forced win after the chosen
                // turn; drop every root that the found strategy also beats.
                auto refute=[&] {
                    while(!b.model && refutation_left>Clock::duration::zero() &&
                          std::none_of(probed.begin(),probed.end(),[&](const Turn& t){return t.count==chosen.count && t.cells==chosen.cells;})) {
                        const auto probe_start=Clock::now();const auto mark=proof.size();
                        const auto query=chosen;probed.push_back(query);int enemy=-1;
                        {
                            Restore restore(b);apply(b,query);proof_nodes=0;
                            proof_deadline=std::min(deadline,probe_start+std::min(refutation_left,allowance/4));
                            try {if(b.winner<0 && forcing_material(b,b.player)) enemy=probe(b,std::min(6,max_depth/2));} catch(const Timeout&) {}
                        }
                        if(enemy<0) {
                            // A probe stopped by its time limit is retried with the
                            // reserved time.
                            if(Clock::now()>=proof_deadline) unsettled.push_back(query);
                            proof.resize(mark);refutation_left-=Clock::now()-probe_start;break;
                        }
                        proof_deadline=std::min(deadline,probe_start+refutation_left);
                        std::vector<bool> refuted(roots.size());
                        for(size_t i=0;i<roots.size();++i) refuted[i]=roots[i].count==query.count && roots[i].cells==query.cells;
                        for(size_t i=0;i<roots.size();++i) if(!refuted[i]) try {
                            Restore restore(b);apply(b,roots[i]);
                            if(b.winner<0) refuted[i]=replay(b,enemy);
                        } catch(const Timeout&) {break;}
                        refutation_left-=Clock::now()-probe_start;
                        if(!std::count(refuted.begin(),refuted.end(),false)) {chosen.score=-mate;break;}
                        size_t j=0;
                        for(size_t i=0;i<roots.size();++i) if(!refuted[i]) roots[j++]=roots[i];
                        roots.resize(j);chosen=roots.front();
                    }
                };
                // Deepen until the last quarter of the allowance, keeping a root
                // that beats an unfinished iteration's earlier scores and is not
                // a proven loss. Stop early when the next iteration is unlikely
                // to finish in time.
                int depth=1;
                auto deepen=[&](bool reserve) {
                    for(;depth<=max_depth;++depth) {
                        // Freeze admission for the whole iteration, including PVS
                        // re-searches. Scores from a different admitted tree cannot
                        // provide bounds; only previous-iteration moves are reused.
                        if(inject_tt) frozen_hints=tt;
                        const auto began=Clock::now();
                        int best=-mate-1;Turn iteration=chosen;
                        for(auto& t:roots) {
                            check();int score;
                            if(!b.model && depth==1 && t.leaf_score_exact) {++nodes;score=t.score;}
                            else {
                                CandidatePause pause(b,depth==1);Restore branch(b);int side=b.player;apply(b,t);
                                score=b.winner==side?mate:-negamax(b,depth-1,-mate-1,-best);
                            }
                            t.score=score;
                            if(score>best) {best=score;iteration=t;if(reserve && score>-mate) chosen=t;}
                            if(best>=mate) break;
                        }
                        chosen=iteration;chosen.score=best;output.depth=depth;
                        std::stable_sort(roots.begin(),roots.end(),[](auto a,auto z){return a.score>z.score;});
                        refute();
                        if(chosen.score>=mate || chosen.score<=-mate) {depth=max_depth+1;return;}
                        const auto now=Clock::now();
                        if(reserve && now+(now-began)*4>deadline) {++depth;return;}
                    }
                };
                // The played turn is probed even when the last iteration changed it.
                // Time left after that continues the search without replacing it
                // from an unfinished iteration.
                const auto end=deadline;
                deadline=end-allowance/4;
                try {deepen(true);} catch(const Timeout&) {}
                deadline=end;refutation_left=end-Clock::now();
                std::erase_if(probed,[&](const Turn& t) {
                    return std::any_of(unsettled.begin(),unsettled.end(),[&](const Turn& u){return u.count==t.count && u.cells==t.cells;});
                });
                if(chosen.score<mate) refute();
                if(depth<=max_depth && chosen.score>-mate) deepen(false);
            } catch(const Timeout&) {}
        }
        output.q1=chosen.cells[0].q;output.r1=chosen.cells[0].r;
        output.q2=chosen.cells[1].q;output.r2=chosen.cells[1].r;
        output.count=chosen.count;output.score=chosen.score;output.nodes=nodes;
        output.elapsed_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        return output;
    }
};
}
extern "C" {
void* hx_new(){try{return new Board;}catch(...){return nullptr;}}
void hx_free(void* p){delete static_cast<Board*>(p);}
int hx_play(void* p,int64_t q,int64_t r){auto& b=*static_cast<Board*>(p);if(!b.legal({q,r}))return 0;b.make({q,r});return 1;}
int hx_undo(void* p){auto& b=*static_cast<Board*>(p);if(b.history.empty())return 0;b.undo();return 1;}
int hx_player(void* p){return static_cast<Board*>(p)->player;}
int hx_remaining(void* p){return static_cast<Board*>(p)->remaining;}
int hx_winner(void* p){return static_cast<Board*>(p)->winner;}
int hx_size(void* p){return int(static_cast<Board*>(p)->history.size());}
int hx_cell(void* p,int index,HxCell* out){auto& b=*static_cast<Board*>(p);if(index<0 || index>=int(b.history.size()))return 0;auto u=b.history[index];*out={u.c.q,u.c.r,u.player};return 1;}
int hx_legal(void* p,int64_t q,int64_t r){return static_cast<Board*>(p)->legal({q,r});}
int hx_moves(void* p,HxCell* out,int cap){auto cells=static_cast<Board*>(p)->legal_moves();for(int i=0;i<std::min(cap,int(cells.size()));++i)out[i]={cells[i].q,cells[i].r,-1};return int(cells.size());}
int hx_search(void* p,int ms,int depth,int width,HxResult* out){if(ms<1 || depth<1 || width<2 || width>128)return 0;try{auto start=Clock::now();Search s(ms,width);*out=s.run(*static_cast<Board*>(p),depth,0,0,&winning_plan());out->elapsed_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return 1;}catch(...){return 0;}}
int hx_search_root(void* p,int ms,int depth,int width,int seconds,int cap,HxResult* out) {
    if(!seconds && !cap) return hx_search(p,ms,depth,width,out);
    if(ms<1 || depth<1 || width<2 || width>128 || seconds<std::max(6,width/2) || seconds>128 || cap<2*width || cap>1024) return 0;
    try {
        auto start=Clock::now();Search search(ms,width);
        *out=search.run(*static_cast<Board*>(p),depth,seconds,cap,&winning_plan());
        out->elapsed_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return 1;
    } catch(...) {return 0;}
}
int hx_search_tt(void* p,int ms,int depth,int width,int seconds,int cap,HxResult* out) {
    if(ms<1 || depth<1 || width<2 || width>128 ||
        ((seconds || cap) && (seconds<std::max(6,width/2) || seconds>128 || cap<2*width || cap>1024))) return 0;
    try {
        auto start=Clock::now();Search search(ms,width,true);
        *out=search.run(*static_cast<Board*>(p),depth,seconds,cap,&winning_plan());
        out->elapsed_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return 1;
    } catch(...) {return 0;}
}
int hx_turns(void* p,int width,int seconds,int cap,HxTurn* out,int capacity) {
    if(width<2 || width>128 || ((seconds || cap) && (seconds<std::max(6,width/2) || seconds>128 || cap<2*width || cap>1024))) return -1;
    auto& b=*static_cast<Board*>(p);if(b.winner>=0) return 0;
    // Proof callers use the original feature/table ordering, as hx_evaluate does.
    Search search(1,width,false);search.positional_proposals=false;
    auto turns=search.turns(b,false);
    if(seconds) turns=search.diversify(b,std::move(turns),seconds,cap,false);
    if(out) for(int i=0;i<std::min(capacity,int(turns.size()));++i) {
        const auto& t=turns[i];out[i]={t.cells[0].q,t.cells[0].r,t.cells[1].q,t.cells[1].r,t.count,t.score};
    }
    return int(turns.size());
}
uint64_t hx_hash(void* p){return static_cast<Board*>(p)->hash();}
// Keep the feature/table evaluation API stable; search adds positional terms.
int hx_evaluate(void* p){auto& b=*static_cast<Board*>(p);return b.score(b.player,false);}
int hx_features(void* p,int32_t* out,int cap){auto& b=*static_cast<Board*>(p);for(int i=0;i<std::min(cap,729);++i)out[i]=b.features[i];return 729;}
int hx_load_table(void* p,const int32_t* weights,int count){
    if(count!=729 || weights[0]!=0) return 0;
    for(int i=0;i<729;++i) if(weights[i]<-10000 || weights[i]>10000) return 0;
    auto& b=*static_cast<Board*>(p);b.learned_score=0;
    if(b.model) b.set_model({});
    for(int i=0;i<729;++i){b.adjustment[i]=weights[i];b.learned_score+=int64_t(b.features[i])*weights[i];}
    return 1;
}
void* hx_model_load(const char* path) {
    try {auto model=nnue::load(path);nnue::error.clear();return new nnue::Handle(std::move(model));}
    catch(const std::exception& e) {nnue::error=e.what();return nullptr;}
}
void hx_model_free(void* p) {delete static_cast<nnue::Handle*>(p);}
const char* hx_model_error() {return nnue::error.c_str();}
int hx_set_model(void* p,void* model) {
    try {static_cast<Board*>(p)->set_model(model?*static_cast<nnue::Handle*>(model):nnue::Handle{});return 1;}
    catch(const std::exception& e) {nnue::error=e.what();return 0;}
}
int hx_nnue_centers(void* p,int64_t* coordinates,int32_t* codes,int capacity) {
    auto& b=*static_cast<Board*>(p);
    std::vector<std::pair<Cell,std::array<int32_t,3>>> result;
    if(b.model) {
        result.reserve(b.centers.count);
        for(const auto& s:b.centers.slots) if(s.hash) result.emplace_back(s.key,s.data.codes);
    } else {
        std::unordered_map<Cell,std::array<int32_t,3>,CellHash> out;
        for(const auto& [c,side]:b.cells) for(int d=0;d<3;++d) for(int k=-5;k<=5;++k)
            out[c+axes[d]*k][d]+=(side+1)*nnue::powers[5-k];
        result.assign(out.begin(),out.end());
    }
    std::sort(result.begin(),result.end(),[](const auto& a,const auto& z){return a.first<z.first;});
    for(int i=0;i<std::min(capacity,int(result.size()));++i) {
        if(coordinates) {coordinates[2*i]=result[i].first.q;coordinates[2*i+1]=result[i].first.r;}
        if(codes) std::copy(result[i].second.begin(),result[i].second.end(),codes+3*i);
    }
    return int(result.size());
}
int hx_nnue_context(void* p,float* out) {
    if(!out) return 0;
    auto x=static_cast<Board*>(p)->context();std::copy(x.begin(),x.end(),out);return 4;
}
int hx_nnue_inputs(void* p,float* out,int capacity) {
    auto x=static_cast<Board*>(p)->inputs();if(out) std::copy_n(x.begin(),std::max(0,std::min(capacity,68)),out);return 68;
}
int hx_nnue_policy_features(void* p,int64_t q,int64_t r,int32_t* out,float* pair) {
    auto& b=*static_cast<Board*>(p);Cell c{q,r};if(!b.legal(c) || !out || !pair) return 0;
    auto codes=b.codes(c);for(int d=0;d<3;++d) out[d]=codes[d]+(b.player+1)*nnue::powers[5];
    auto correlation=b.pair(c);std::copy(correlation.begin(),correlation.end(),pair);return 1;
}
int hx_nnue_policy_batch(void* p,const int64_t* coordinates,int count,int32_t* codes,float* pairs) {
    if(count<0 || (count && (!coordinates || !codes || !pairs))) return 0;
    for(int i=0;i<count;++i) {
        const size_t row=size_t(i);
        if(!hx_nnue_policy_features(p,coordinates[2*row],coordinates[2*row+1],codes+3*row,pairs+4*row)) return 0;
    }
    return 1;
}
float hx_nnue_rank(void* p,int64_t q,int64_t r) {
    auto& b=*static_cast<Board*>(p);if(!b.legal({q,r})) return std::numeric_limits<float>::quiet_NaN();
    return b.rank({q,r},b.rank_context());
}
int hx_candidates(void* p,int limit,HxCell* out,int capacity) {
    if(limit<1 || limit>128) return -1;
    auto& b=*static_cast<Board*>(p);if(b.winner>=0) return 0;
    auto cells=Search::candidates(b,limit);
    if(out) for(int i=0;i<std::min(capacity,int(cells.size()));++i) out[i]={cells[i].q,cells[i].r,-1};
    return int(cells.size());
}
int hx_tactical(void* p) {
    auto& b=*static_cast<Board*>(p);
    if(b.winner>=0) return 0;
    for(int side=0;side<2;++side) {
        for(const auto& completion:b.completions(side,side==b.player?b.remaining:2)) {
            // Each empty belongs to a six-cell window containing stones, so it
            // is already within the legal radius before either placement.
            if(std::all_of(completion.begin(),completion.end(),[&](Cell c){return b.legal(c);})) return 1;
        }
    }
    return 0;
}
}
