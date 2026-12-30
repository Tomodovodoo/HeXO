// The board of a search. Included by gumbel.cpp after the rules (hexo.cpp) and the threat solver.
#pragma once
namespace gumbel {
// The placements in order, whose turn it is and who has won. The stones also lie on the threat solver's torus, a bit per
// cell and window, which shows a six, a four and the cells in reach at a glance. Only stones too far apart for it are
// looked up in the list.
struct TreeBoard {
 struct Placed {
  Cell c;int player=0,remaining=1,winner=-1;   // before the placement
  bool down=false;                             // lies on the torus
  std::array<int64_t,4> box{};                 // of all stones so far: the least and the greatest q, then r
 };
 std::vector<Placed> history;std::vector<Cell> cells;int player=0,remaining=1,winner=-1;   // `cells`: the placements alone
 // The player whose stone lies at c, -1 for none.
 int at(Cell c)const {for(const auto& u:history)if(u.c==c)return u.player;return -1;}
 bool legal(Cell c)const {
  if(winner>=0)return false;
  if(history.empty())return c==Cell{0,0};
  bool near=false;
  for(const auto& u:history){const int64_t q=c.q-u.c.q,r=c.r-u.c.r;if(!q && !r)return false;near|=std::max({std::abs(q),std::abs(r),std::abs(q+r)})<=8;}
  return near;
 }
 void make(Cell c){
  cells.push_back(c);auto& u=history.emplace_back();u.c=c;u.player=player;u.remaining=remaining;u.winner=winner;u.box={c.q,c.q,c.r,c.r};
  if(history.size()>1){const auto& b=history[history.size()-2].box;u.box={std::min(c.q,b[0]),std::max(c.q,b[1]),std::min(c.r,b[2]),std::max(c.r,b[3])};}
  u.down=!apart && std::max(u.box[1]-u.box[0],u.box[3]-u.box[2])<=hexo::threat::reach;
  if(u.down)torus.flip(id(c),player);else ++apart;
  if(six(c))winner=player;
  if(!--remaining){player=1-player;remaining=2;}
 }
 void undo(){
  const auto& u=history.back();player=u.player;remaining=u.remaining;winner=u.winner;
  if(u.down)torus.flip(id(u.c),player);else --apart;
  history.pop_back();cells.pop_back();
 }
 // Moves to the position after `moves`, undoing and placing only what differs from this one. False, with the board where it
 // was, when one of them is not legal in its place.
 bool go(const std::vector<Cell>& moves){
  size_t common=0;while(common<moves.size() && common<cells.size() && cells[common]==moves[common])++common;
  const std::vector<Cell> undone(cells.begin()+ptrdiff_t(common),cells.end());
  auto back=[&]{while(history.size()>common)undo();};
  back();
  for(size_t i=common;i<moves.size();++i){
   if(legal(moves[i])){make(moves[i]);continue;}
   back();for(Cell c:undone)make(c);
   return false;
  }
  return true;
 }
 // The legal moves in sorted order, by runs along r: start(moves, runs) says how many there are, then run(q, r, size) names
 // the moves (q, r) to (q, r+size-1).
 template<class Start,class Run> void legal_runs(Start start,Run run)const {
  const bool compact=winner<0 && !history.empty() && !apart;
  const int columns=compact?int(history.back().box[1]-history.back().box[0])+17:0,rows=compact?int(history.back().box[3]-history.back().box[2])+17:0;
  if(!compact || std::max(columns,rows)>64){
   const auto all=moves_after(history,winner,[]{},[](int64_t q,int64_t r){return Cell{q,r};});
   const auto begins=[&](size_t i){return !i || all[i].q!=all[i-1].q || all[i].r!=all[i-1].r+1;};
   size_t runs=0;for(size_t i=0;i<all.size();++i)runs+=begins(i);
   start(all.size(),runs);
   for(size_t i=0,end;i<all.size();i=end){for(end=i+1;end<all.size() && !begins(end);)++end;run(all[i].q,all[i].r,int(end-i));}
   return;
  }
  const auto& box=history.back().box;
  // A word for every column of the stones' box and eight cells around it, from its lowest row up.
  const int64_t q0=box[0]-8,r0=box[2]-8;std::array<uint64_t,64> taken,near{};
  for(int i=0;i<columns;++i){const auto& line=torus.lines[1][size_t((q0+i)&63)];taken[size_t(i)]=std::rotr(line.stones[0]|line.stones[1],int(r0&63));}
  for(int i=8;i<columns-8;++i)if(const uint64_t low=taken[size_t(i)]>>8){
   // Eight columns away a stone reaches nine cells, and one more with every column nearer.
   uint64_t run=low|low<<1;run|=run<<2;run|=run<<4;
   near[size_t(i)]|=run|run<<8|low<<16;
   for(int k=1;k<=8;++k){const uint64_t reach=run|run<<(9-k);near[size_t(i+k)]|=reach;near[size_t(i-k)]|=reach<<k;}
  }
  size_t moves=0,runs=0;
  for(int i=0;i<columns;++i){auto& line=near[size_t(i)];line&=~taken[size_t(i)];moves+=size_t(std::popcount(line));runs+=size_t(std::popcount(line&~(line<<1)));}
  start(moves,runs);
  for(int i=0;i<columns;++i)for(uint64_t left=near[size_t(i)];left;){
   const int from=std::countr_zero(left),size=std::countr_one(left>>from);
   run(q0+i,r0+from,size);left&=left+(uint64_t(1)<<from);   // the carry clears the run
  }
 }
 std::vector<Cell> legal_moves()const {
  std::vector<Cell> out;
  legal_runs([&](size_t moves,size_t){out.reserve(moves);},[&](int64_t q,int64_t r,int size){for(int k=0;k<size;++k)out.push_back({q,r+k});});
  return out;
 }
 // The sets of at most `stones` empty cells, each in order, that give p six in a row, in sorted order.
 std::vector<std::vector<Cell>> completions(int p,int stones=2)const {
  std::vector<std::vector<Cell>> out;
  if(history.empty())return out;
  if(apart){
   for(const auto& u:history)if(u.player==p)for(const Cell axis:axes)for(int k=0;k<6;++k){
    std::vector<Cell> gaps;bool open=true;
    for(int j=0;j<6 && open;++j){const Cell c=u.c+axis*(j-k);const int owner=at(c);if(owner<0)gaps.push_back(c);open=owner!=1-p && int(gaps.size())<=stones;}
    if(open && !gaps.empty())out.push_back(std::move(gaps));
   }
  }else{
   // The gaps of a four lie at most two cells outside the box, and the torus has room for them on either side.
   const auto& box=history.back().box;const int64_t q0=box[0]-(63-(box[1]-box[0]))/2,r0=box[2]-(63-(box[3]-box[2]))/2;
   hexo::threat::axes([&]<int axis>(){
    // Rows, columns, or the lines of one q+r.
    const int64_t first=axis==0?box[2]:axis==1?box[0]:box[0]+box[2],last=axis==0?box[3]:axis==1?box[1]:std::min(box[1]+box[3],first+63);
    for(int64_t k=first;k<=last;++k){
     const unsigned i=unsigned(k&63);const auto& line=torus.lines[axis][i];if(std::popcount(line.stones[p])<4)continue;
     for(uint64_t windows=line.open(p).four;windows;windows&=windows-1){
      const unsigned start=unsigned(std::countr_zero(windows));unsigned gaps=~unsigned(std::rotr(line.stones[p],int(start)))&63;
      if(!gaps || std::popcount(gaps)>stones)continue;
      auto& set=out.emplace_back();
      for(;gaps;gaps&=gaps-1){const auto c=hexo::threat::cell<axis>(i,start+unsigned(std::countr_zero(gaps)));set.push_back({q0+((c%64-q0)&63),r0+((c/64-r0)&63)});}
     }
    }
    return false;
   });
  }
  std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());
  return out;
 }
private:
 hexo::threat::Grid torus;int apart=0;   // how many of the last stones do not lie on it
 static hexo::threat::Id id(Cell c){return hexo::threat::torus({c.q,c.r});}
 // Whether the stone just placed at c makes six in a row.
 bool six(Cell c)const {
  if(!apart)return hexo::threat::axes([&]<int axis>(){
   return torus.lines[axis][hexo::threat::spot<axis>(id(c)).line].six(player);});
  return std::any_of(std::begin(axes),std::end(axes),[&](Cell axis){
   int run=1;for(int way:{-1,1})for(int k=1;k<6 && at(c+axis*(way*k))==player;++k)++run;return run>=6;});
 }
};
}
