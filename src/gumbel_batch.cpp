#include "hexo.hpp"
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int hxg_encode(void*,int,uint8_t*,int,int64_t*,int64_t*);
extern "C" int hxg_encode_rect(void*,int,uint8_t*,int,int64_t*,int64_t*);
extern "C" int hxg_legal(void*,int,int64_t*);

// Two-pass pending-leaf encoder. Each info row holds the crop side, hxg_encode's nine fields,
// then offsets into the contiguous plane and legal buffers. Null planes query the layout.
// The caller owns every pending request for both passes; this does not select or fulfill leaves.
static int encode_many(void* const* trees,const int* ids,int count,int64_t* info,
 uint8_t* planes,int64_t plane_capacity,int64_t* cells,int64_t* actions,int64_t legal_capacity,bool rectangular){
 try {
  if(count<0 || (count && (!trees || !ids || !info)) || plane_capacity<0 || legal_capacity<0)
   throw std::runtime_error("Invalid leaf batch buffers");
  if(planes && (!cells || !actions))throw std::runtime_error("Missing leaf batch outputs");
  int64_t bytes=0,legal=0;int fields=rectangular?13:12;auto encode=rectangular?hxg_encode_rect:hxg_encode;
  for(int i=0;i<count;++i){
   if(!trees[i])throw std::runtime_error("Missing leaf batch tree");
   int64_t* row=info+fields*int64_t(i);
   if(!planes){
    std::array<int64_t,10> metadata{};
    row[0]=encode(trees[i],ids[i],nullptr,0,nullptr,metadata.data());
    std::copy(metadata.begin(),metadata.begin()+9,row+1);if(rectangular)row[12]=metadata[9];
    if(!row[0])return 0;
    row[10]=bytes;row[11]=legal;
   } else if(row[10]!=bytes || row[11]!=legal)throw std::runtime_error("Invalid leaf batch offsets");
   if(row[0]==-2){
    if(planes && encode(trees[i],ids[i],nullptr,0,nullptr,nullptr)!=-2)
     throw std::runtime_error("Changed leaf batch layout");
    continue;
   }
   if(row[0]<1 || row[0]>256 || row[1]<1)throw std::runtime_error("Invalid leaf batch layout");
   if(planes && hxg_legal(trees[i],ids[i],nullptr)!=row[1])
    throw std::runtime_error("Changed leaf batch legal list");
   int64_t width=rectangular?row[12]:row[0];
   if(width<1 || width>256)throw std::runtime_error("Invalid leaf batch width");
   bytes+=8*row[0]*width;legal+=row[1];
   if(planes && (bytes>plane_capacity || legal>legal_capacity))
    throw std::runtime_error("Leaf batch buffer too small");
  }
  if(planes)for(int i=0;i<count;++i){
   int64_t* row=info+fields*int64_t(i);
   if(row[0]==-2)continue;
   std::array<int64_t,10> metadata{};int64_t width=rectangular?row[12]:row[0];
   int side=encode(trees[i],ids[i],planes+row[10],int(8*row[0]*width),cells+row[11],metadata.data());
   if(!side)return 0;
   if(side!=row[0] || (rectangular && metadata[9]!=row[12]))throw std::runtime_error("Changed leaf batch crop");
   hxg_legal(trees[i],ids[i],actions+2*row[11]);
  }
  return 1;
 } catch(const std::exception& e){gumbel::error=e.what();return 0;}
}

extern "C" HX_API int hxg_encode_many(void* const* trees,const int* ids,int count,int64_t* info, uint8_t* planes,int64_t plane_capacity,int64_t* cells,int64_t* actions,int64_t legal_capacity){return encode_many(trees,ids,count,info,planes,plane_capacity,cells,actions,legal_capacity,false);}
extern "C" HX_API int hxg_encode_many_rect(void* const* trees,const int* ids,int count,int64_t* info, uint8_t* planes,int64_t plane_capacity,int64_t* cells,int64_t* actions,int64_t legal_capacity){return encode_many(trees,ids,count,info,planes,plane_capacity,cells,actions,legal_capacity,true);}

namespace packing {
std::pair<int,int> canvas(const Crop& crop,bool rectangular){
 if(rectangular)return {std::max(24,(crop.height+7)/8*8),std::max(24,(crop.width+7)/8*8)};
 for(int side:{24,32,40,48,64,96,128,192,256})if(side>=std::max(crop.height,crop.width))return {side,side};
 throw std::runtime_error("Crop exceeds every canvas");
}
void render(const uint8_t* cells,const Crop& crop,int remaining,int height,int width,uint8_t* planes,size_t area,int stride){
 std::memset(planes,0,8*area);
 for(int y=0;y<height;++y)std::memset(planes+(remaining==1?4:5)*area+size_t(y)*stride,1,size_t(width));
 uint8_t* row=planes+size_t((height-crop.height)/2)*stride+(width-crop.width)/2;
 for(int y=0;y<crop.height;++y,row+=stride,cells+=crop.width){
  std::memset(row+3*area,1,size_t(crop.width));
  for(int x=0;x<crop.width;++x){const int c=cells[x];
   row[x]=c&1;row[area+x]=c>>1&1;row[2*area+x]=c>>2&1;row[6*area+x]=c>>3&1;row[7*area+x]=c>>4&1;}
 }
}
struct Group { int side,width;std::vector<int> rows; };
// A row's board as hexnet2 draws it, in cells of its crop: the box of the stones plus a margin, empty without stones. With
// `near` it shows only the cells within that margin's distance of a stone.
struct Board { int row,left,top,width,height;bool near; };
// Boards stacked into `height` rows of `width` cells, each followed by a padding row and padded to the width.
struct Strip { int width,height;std::vector<Board> boards; };
// Recent warmed GPU service observations fit milliseconds per executed cell
// and per launch. The bounded window adapts to the model/device/load without
// making a first-use graph capture look like ordinary inference cost.
struct Costs {
 std::array<std::array<double,3>,64> samples{};int count=0,next=0;
 double cc=0,cl=0,ll=0,cy=0,ly=0,cell=0,launch=0;bool fitted=false;
 void learn(const double* rows,int size){
  if(size<0 || (size && !rows))throw std::runtime_error("Missing inference cost observations");
  for(int i=0;i<size;++i)for(int j=0;j<3;++j)if(!std::isfinite(rows[3*i+j]) || rows[3*i+j]<=0)
   throw std::runtime_error("Invalid inference cost observation");
  auto add=[&](const std::array<double,3>& s,double sign){double c=s[0],l=s[1],y=s[2];cc+=sign*c*c;cl+=sign*c*l;ll+=sign*l*l;cy+=sign*c*y;ly+=sign*l*y;};
  for(int i=0;i<size;++i){if(count==int(samples.size()))add(samples[next],-1);else ++count;
   samples[next]={rows[3*i],rows[3*i+1],rows[3*i+2]};add(samples[next],1);next=(next+1)%samples.size();}
  double det=cc*ll-cl*cl;if(count<4 || det<=1e-12*cc*ll)return;
  double a=(cy*ll-ly*cl)/det,b=(ly*cc-cy*cl)/det;
  if(b<0){b=0;a=cy/cc;}
  if(a>0 && std::isfinite(a) && std::isfinite(b)){cell=a;launch=b;fitted=true;}
 }
};
// A batch of pending positions. It is drawn while their trees are alive and holds everything it needs afterwards, so a
// cancelled subscriber need not keep a tree alive.
struct Batch {
 struct Snapshot {};
 // A position, drawn once and shared by every batch that holds it: `cells` is the crop a byte per cell (gumbel::draw)
 // and `index` each legal move's cell in it, -1 outside, in one allocation. The canvas is that of an engine that needs
 // common shapes, with the crop in its middle. Without one (height 0) the position is too wide to encode.
 struct Row {
  Crop crop;int height=0,width=0,remaining=0,moves=0,outside=0;
  std::shared_ptr<int32_t[]> index;const uint8_t* cells=nullptr;std::shared_ptr<const gumbel::Moves> legal;
  int top()const {return (height-crop.height)/2;}
  int left()const {return (width-crop.width)/2;}
 };
 std::vector<Row> rows;
 std::vector<feeding::PredictionPtr> predictions;                                 // by row, null until it is decoded
 std::vector<int64_t> offsets,actions;std::vector<double> logits,values;          // outputs() in contiguous arrays
 std::vector<Group> groups;std::vector<Strip> strips;bool sealed=false,mixed=false;
 Batch(void* const* trees,const int* requests,int count,int merge_cells,bool rectangular=false){
  if(count<1 || merge_cells<0)throw std::runtime_error("Invalid packed batch size");
  rows.reserve(count);
  for(int i=0;i<count;++i){
   if(!trees[i])throw std::runtime_error("Missing leaf batch tree");
   auto leaf=gumbel::leaf(trees[i],requests[i]);auto& row=rows.emplace_back();if(!leaf.crop)continue;
   row.crop=*leaf.crop;std::tie(row.height,row.width)=canvas(row.crop,rectangular);
   row.remaining=leaf.remaining;row.moves=int(leaf.moves->size());row.legal=std::move(leaf.moves);
   const size_t cells=size_t(row.crop.height)*row.crop.width;
   row.index.reset(new int32_t[row.moves+(cells+3)/4]);
   auto* crop=reinterpret_cast<uint8_t*>(row.index.get()+row.moves);std::memset(crop,0,cells);row.cells=crop;
   row.outside=gumbel::draw(trees[i],requests[i],row.crop,crop,row.index.get());
  }
  lay_out(merge_cells);
 }
 // Rows of other batches, in the given order.
 Batch(void* const* sources,const int* ids,int count,int merge_cells,Snapshot){
  if(count<1 || merge_cells<0)throw std::runtime_error("Invalid snapshot combination");
  rows.reserve(count);
  for(int i=0;i<count;++i){
   if(!sources[i])throw std::runtime_error("Missing row snapshot");
   const auto& source=*static_cast<const Batch*>(sources[i]);
   if(ids[i]<0 || ids[i]>=int(source.rows.size()))throw std::runtime_error("Invalid snapshot row");
   rows.push_back(source.rows[ids[i]]);
  }
  lay_out(merge_cells);
 }
 void lay_out(int merge_cells){
  predictions.resize(rows.size());
  std::map<std::pair<int,int>,std::vector<int>> by_size;
  for(size_t i=0;i<rows.size();++i)if(const auto& row=rows[i];row.height)by_size[{row.height,row.width}].push_back(int(i));
   else predictions[i]=std::make_shared<feeding::Prediction>();
  // Match the evaluator's adjacent-size merge, retaining every row's original mapping.
  regroup(std::move(by_size),merge_cells);
 }
 void regroup(std::map<std::pair<int,int>,std::vector<int>> by_size,int merge_cells){
  mixed=by_size.size()>1;
  for(auto it=by_size.begin();it!=by_size.end();){auto next=std::next(it);if(next==by_size.end())break;
   if(next->first.first>=it->first.first && next->first.second>=it->first.second && int64_t(it->second.size())*(next->first.first*next->first.second-it->first.first*it->first.second)<merge_cells){
    next->second.insert(next->second.begin(),it->second.begin(),it->second.end());by_size.erase(it);
   }
   it=next;
  }
  for(auto& [shape,rows]:by_size)groups.push_back({shape.first,shape.second,std::move(rows)});
 }
 void plan(const Costs& cost,const int64_t* limits,int size,int step,bool rectangular=false,bool stepped=false){
  if(sealed)throw std::runtime_error("Packed layout already submitted");
  if(size<0 || (size && !limits) || step<1)throw std::runtime_error("Missing inference capture limits");
  std::map<std::pair<int,int>,int> caps,steps;int fields=stepped?4:rectangular?3:2;
  for(int i=0;i<size;++i){int64_t s=limits[fields*i],w=rectangular?limits[fields*i+1]:s,cap=limits[fields*i+(rectangular?2:1)];
   if(s<1 || s>256 || w<1 || w>256 || cap<1 || cap>128 || (cap&(cap-1)))throw std::runtime_error("Invalid inference capture limit");
   caps[{int(s),int(w)}]=int(cap);
   if(stepped){int64_t outer=limits[fields*i+3];if(outer<1 || outer>step || outer>cap)throw std::runtime_error("Invalid inference transfer step");
    steps[{int(s),int(w)}]=int(outer);}}
  std::map<std::pair<int,int>,std::vector<int>> by_size;
  for(int i=0;i<int(rows.size());++i){const auto& row=rows[i];if(!row.height)continue;
   if(predictions[i])throw std::runtime_error("Packed prediction already completed");
   by_size[{row.height,row.width}].push_back(i);}
  groups.clear();for(auto& [shape,rows]:by_size)groups.push_back({shape.first,shape.second,std::move(rows)});
  if(!cost.fitted)return;
  auto units=[&](int rows,int side,int width,int limit){double cells=0;int launches=0;
   int outer=stepped?steps.at({side,width}):step;
   while(rows){int chunk=std::min(rows,outer);rows-=chunk;
    while(chunk>limit){cells+=double(limit)*side*width;++launches;chunk-=limit;}
    if(limit>=128 && chunk>64 && chunk<=96){cells+=64.*side*width;++launches;chunk-=64;}
    if(limit>=64 && chunk>32 && chunk<=(side==40 && width==40?56:48)){cells+=32.*side*width;++launches;chunk-=32;}
    if(chunk>16 && chunk<=24){cells+=16.*side*width;++launches;chunk-=16;}
    if(chunk){int cap=1;while(cap<chunk)cap*=2;cells+=double(cap)*side*width;++launches;}
   }
   return std::pair{cells,launches};
  };
  if(rectangular && std::any_of(groups.begin(),groups.end(),[](const auto& g){return g.side!=g.width;})){
   auto score=[&](int rows,int height,int width){auto cap=caps.find({height,width});
    if(cap==caps.end())return std::numeric_limits<double>::infinity();
    auto [cells,launches]=units(rows,height,width,cap->second);return cost.cell*cells+cost.launch*launches;};
   // Shapes need not form a containment chain. Merge any two groups whose
   // bounding canvas has lower measured execution cost than separate forwards.
   for(;;){double saving=0;int first=-1,second=-1;
    for(int i=0;i<int(groups.size());++i)for(int j=i+1;j<int(groups.size());++j){
     auto& a=groups[i];auto& b=groups[j];
     double gain=score(int(a.rows.size()),a.side,a.width)+score(int(b.rows.size()),b.side,b.width)
       -score(int(a.rows.size()+b.rows.size()),std::max(a.side,b.side),std::max(a.width,b.width));
     if(gain>saving){saving=gain;first=i;second=j;}
    }
    if(first<0)break;
    auto& a=groups[first];auto& b=groups[second];a.side=std::max(a.side,b.side);a.width=std::max(a.width,b.width);
    a.rows.insert(a.rows.end(),b.rows.begin(),b.rows.end());groups.erase(groups.begin()+second);
   }
   return;
  }
  // A partition may merge adjacent sizes into its largest canvas. Score the
  // actual capture segments, including padding; retain every original row.
  std::vector<double> best(groups.size()+1,std::numeric_limits<double>::infinity());std::vector<int> before(best.size());best[0]=0;
  for(int end=1;end<int(best.size());++end){int rows=0;
   for(int start=end-1;start>=0;--start){rows+=int(groups[start].rows.size());
    auto& target=groups[end-1];auto cap=caps.find({target.side,target.width});if(cap==caps.end()){
     if(start==end-1){best[end]=best[start];before[end]=start;}break;
    }
    if(!caps.contains({groups[start].side,groups[start].width}) || groups[start].side>target.side || groups[start].width>target.width)break;
    auto [cells,launches]=units(rows,target.side,target.width,cap->second);double score=best[start]+cost.cell*cells+cost.launch*launches;
    if(score<best[end]){best[end]=score;before[end]=start;}
   }
  }
  std::vector<Group> planned;
  for(int end=int(groups.size());end;){int start=before[end];Group g{groups[end-1].side,groups[end-1].width,{}};
   for(int i=start;i<end;++i)g.rows.insert(g.rows.end(),groups[i].rows.begin(),groups[i].rows.end());
   planned.push_back(std::move(g));end=start;
  }
  std::reverse(planned.begin(),planned.end());groups=std::move(planned);
 }
 Group& group(int index){if(index<0 || index>=int(groups.size()))throw std::runtime_error("Invalid packed batch group");return groups[index];}
 void pack_range(int index,int start,int count,uint8_t* output,int64_t capacity){auto& g=group(index);int area=g.side*g.width;
  if(start<0 || count<1 || start>int(g.rows.size())-count)throw std::runtime_error("Invalid packed feature rows");
  int64_t bytes=8*int64_t(area)*count;
  if(!output || capacity<bytes)throw std::runtime_error("Packed plane buffer too small");
  sealed=true;
  // A row on a smaller canvas than its group's keeps it, in the first corner.
  for(int i=0;i<count;++i){const auto& row=rows[g.rows[start+i]];
   render(row.cells,row.crop,row.remaining,row.height,row.width,output+8*int64_t(area)*i,size_t(area),g.width);}
 }
 void pack(int index,uint8_t* output,int64_t capacity){pack_range(index,0,int(group(index).rows.size()),output,capacity);}
 // The browser ONNX model consumes LineFeatures rather than the eight raw
 // planes used by the native fused backend. Preserve that input contract in
 // one compiled call, including crop masks, padded canvases and zero channels.
 void features(int index,int start,int count,float* output,int64_t capacity){
  auto& g=group(index);int side=g.side,width=g.width,area=side*width;int64_t stride=20*int64_t(area);
  if(!output || count<1 || capacity<stride*count)throw std::runtime_error("Packed feature buffer too small");
  std::vector<uint8_t> input(8*int64_t(area)*count);pack_range(index,start,count,input.data(),int64_t(input.size()));
  std::fill(output,output+stride*count,0.f);
  std::vector<uint8_t> open(2*area),best(2*area);
  auto inside=[&](int x,int y){return x>=0 && y>=0 && x<width && y<side;};
  constexpr int axes[3][2]={{1,0},{0,1},{1,-1}};
  for(int row=0;row<count;++row){auto* src=input.data()+8*int64_t(area)*row;auto* out=output+stride*row;
   auto* own=src;auto* opp=src+area;auto* mask=src+3*area;std::fill(best.begin(),best.end(),0);
   for(int channel=0;channel<8;++channel)for(int j=0;j<area;++j)out[channel*area+j]=float(src[channel*area+j]*mask[j]);
   for(int axis=0;axis<3;++axis){int dx=axes[axis][0],dy=axes[axis][1];std::fill(open.begin(),open.end(),0);
    for(int y=0;y<side;++y)for(int x=0;x<width;++x){int o=0,p=0,m=0;
     for(int i=0;i<6;++i){int u=x+i*dx,v=y+i*dy;if(!inside(u,v))break;int j=v*width+u;o+=own[j];p+=opp[j];m+=mask[j];}
     if(m==6){int j=y*width+x;if(!p)open[j]=uint8_t(o);if(!o)open[area+j]=uint8_t(p);}
    }
    for(int player=0;player<2;++player)for(int y=0;y<side;++y)for(int x=0;x<width;++x){uint8_t b=0;
     for(int i=0;i<6;++i){int u=x-i*dx,v=y-i*dy;if(inside(u,v))b=std::max(b,open[player*area+v*width+u]);}
     int j=y*width+x;out[(8+3*player+axis)*area+j]=(float(b)/6.f)*float(mask[j]);best[player*area+j]=std::max(best[player*area+j],b);
    }
   }
   for(int j=0;j<area;++j)if(mask[j] && !own[j] && !opp[j]){
    out[14*area+j]=best[j]>=4;out[15*area+j]=best[area+j]>=4;
    out[16*area+j]=best[j]>=5;out[17*area+j]=best[area+j]>=5;
   }
  }
 }
 void complete(int id,std::shared_ptr<feeding::Prediction> p,float win_logit,float doubt_logit){
  p->value=std::tanh(double(win_logit)/2);
  p->doubt=std::max(double(doubt_logit),0.)+std::log1p(std::exp(-std::abs(double(doubt_logit))));   // softplus
  p->complete();predictions[id]=std::move(p);
 }
 // Which cells of its rectangle a board shows.
 std::vector<uint8_t> shown(const Board& b)const {
  std::vector<uint8_t> out(size_t(b.height)*b.width,uint8_t(!b.near));if(!b.near)return out;
  const auto& row=rows[b.row];const int reach=8-b.top;    // a crop is the box of the stones plus 8 cells
  for(int y=0;y<b.height;++y)for(int x=0;x<b.width;++x)if(row.cells[size_t(b.top+y)*row.crop.width+b.left+x]&3)
   for(int d=std::max(-reach,-y);d<=reach && y+d<b.height;++d){
    const int from=std::max(0,x-reach-std::min(d,0)),to=std::min(b.width-1,x+reach-std::max(d,0));
    std::memset(out.data()+size_t(y+d)*b.width+from,1,size_t(to-from+1));}
  return out;
 }
 // Finite predictions of a row that has none: policy[0] is that of the crop's first cell, and its rows are `stride`
 // apart.
 void decode_row(int id,const float* policy,int stride,float far_logit,float win_logit,float doubt_logit=NO_DOUBT){
  const auto& row=rows[id];const float far=far_logit-(row.outside?std::log(float(row.outside)):0.f);
  auto prediction=std::make_shared<feeding::Prediction>();prediction->logits.resize(size_t(row.moves));
  float* out=prediction->logits.data();const int32_t* index=row.index.get();const int width=row.crop.width;
  if(stride==width)for(int j=0;j<row.moves;++j){const int cell=index[j];out[j]=cell<0?far:policy[cell];}
  else for(int j=0;j<row.moves;++j){const int cell=index[j];out[j]=cell<0?far:policy[int64_t(cell/width)*stride+cell%width];}
  complete(id,std::move(prediction),win_logit,doubt_logit);
 }
 void decode(int index,int start,int count,const float* output,int64_t capacity){auto& g=group(index);int stride=g.side*g.width+2;
  if(start<0 || count<1 || start>int(g.rows.size())-count || !output || capacity<int64_t(count)*stride)
   throw std::runtime_error("Invalid packed prediction buffers");
  // Validate before writing, including grid cells outside the legal mask.
  for(int64_t i=0;i<int64_t(count)*stride;++i)if(!std::isfinite(output[i]))throw std::runtime_error("Nonfinite dense model predictions");
  for(int i=start;i<start+count;++i)if(predictions[g.rows[i]])throw std::runtime_error("Duplicate packed row completion");
  for(int i=0;i<count;++i){const float* prediction=output+int64_t(i)*stride;const int id=g.rows[start+i];decode_row(id,prediction+corner(g,id),g.width,prediction[stride-2],prediction[stride-1]);}
 }
 void decode_split(int index,int start,int count,const float* policy,const float* far,const float* value){auto& g=group(index);int area=g.side*g.width;
  if(start<0 || count<1 || start>int(g.rows.size())-count || !policy || !far || !value)throw std::runtime_error("Invalid split prediction buffers");
  for(int64_t i=0;i<int64_t(count)*area;++i)if(!std::isfinite(policy[i]))throw std::runtime_error("Nonfinite dense model predictions");
  for(int i=0;i<count;++i){
   if(!std::isfinite(far[i]) || !std::isfinite(value[i]))throw std::runtime_error("Nonfinite dense model predictions");
   if(predictions[g.rows[start+i]])throw std::runtime_error("Duplicate packed row completion");
  }
  for(int i=0;i<count;++i){const int id=g.rows[start+i];decode_row(id,policy+int64_t(i)*area+corner(g,id),g.width,far[i],value[i]);}
 }
 // The crop's first cell in a row's place on its group's canvas.
 int corner(const Group& g,int id)const {const auto& row=rows[id];return row.top()*g.width+row.left();}
 // `policy` holds the crop's cells row by row without the outer `inset` on every side, for engines that need no canvas.
 void decode_crop(int id,int inset,const float* policy,float far_logit,float win_logit,float doubt_logit){
  if(predictions[id])throw std::runtime_error("Duplicate packed row completion");
  if(!inset){decode_row(id,policy,rows[id].crop.width,far_logit,win_logit,doubt_logit);return;}
  const Board b=board(id,inset,false);decode_board(b,policy,b.width,far_logit,win_logit,doubt_logit);
 }
 // The prediction of a row that has none from the policy on its board, whose rows are `stride` apart. The legal cells
 // outside and those that hold UNSEEN share the far logit equally.
 void decode_board(const Board& b,const float* policy,int stride,float far_logit,float win_logit,float doubt_logit){
  const auto& row=rows[b.row];auto prediction=std::make_shared<feeding::Prediction>();prediction->logits.resize(size_t(row.moves));
  float* out=prediction->logits.data();const uint32_t width=uint32_t(row.crop.width);std::vector<int> outside;
  for(int j=0;j<row.moves;++j){
   const int cell=row.index[j];const uint32_t c=uint32_t(std::max(cell,0)),y=c/width,x=c-y*width;
   const bool inside=cell>=0 && x-uint32_t(b.left)<uint32_t(b.width) && y-uint32_t(b.top)<uint32_t(b.height);
   const float logit=inside?policy[int64_t(y-b.top)*stride+(x-b.left)]:UNSEEN;
   if(logit!=UNSEEN)out[j]=logit;else outside.push_back(j);
  }
  if(!outside.empty()){const float rest=far_logit-std::log(float(outside.size()));for(int j:outside)out[j]=rest;}
  complete(b.row,std::move(prediction),win_logit,doubt_logit);
 }
 // A crop is the box of all legal cells; the board lies `inset` cells inside it.
 Board board(int id,int inset,bool near)const {
  const auto& crop=rows[id].crop;const int width=crop.width-2*inset,height=crop.height-2*inset;
  return width>0 && height>0?Board{id,inset,inset,width,height,near}:Board{id,0,0,0,0,false};
 }
 // Cut the undecoded rows into strips of at most `capacity` cells whose widths are multiples of `step`, so that their cells
 // plus `launch` for every strip, the cells a forward's fixed cost is worth, are fewest.
 int cut(int inset,bool near,int step,int64_t capacity,int64_t launch){
  if(sealed)throw std::runtime_error("Packed layout already submitted");
  if(inset<0 || step<1 || launch<0)throw std::runtime_error("Invalid strip layout");
  std::map<int,std::vector<Board>> by_width;
  for(int i=0;i<int(rows.size());++i)if(!predictions[i]){const Board b=board(i,inset,near);by_width[(b.width+step)/step*step].push_back(b);}
  std::vector<int> widths;std::vector<int64_t> height{0};    // height[i]: rows of the first i widths
  for(auto& [width,boards]:by_width){int64_t n=0;for(auto& b:boards){n+=b.height+1;if((b.height+1)*int64_t(width)>capacity)throw std::runtime_error("Board larger than a strip");}
   widths.push_back(width);height.push_back(height.back()+n);}
  const int n=int(widths.size());std::vector<int64_t> best(n+1,std::numeric_limits<int64_t>::max());std::vector<int> before(n+1);best[0]=0;
  for(int end=1;end<=n;++end)for(int start=0;start<end;++start){
   const int64_t cells=(height[end]-height[start])*widths[end-1],cost=best[start]+cells+launch*((cells+capacity-1)/capacity);
   if(cost<best[end]){best[end]=cost;before[end]=start;}
  }
  strips.clear();
  for(int end=n;end;end=before[end]){
   const int width=widths[end-1];const int64_t cells=(height[end]-height[before[end]])*width,parts=(cells+capacity-1)/capacity,share=cells/parts;
   strips.push_back({width,0,{}});
   for(int i=before[end];i<end;++i)for(auto& b:by_width[widths[i]]){
    auto* s=&strips.back();    // equal parts, unless their last boards do not fit
    if(s->height && (int64_t(s->height+b.height+1)*width>capacity || int64_t(s->height)*width>=share)){strips.push_back({width,0,{}});s=&strips.back();}
    s->boards.push_back(b);s->height+=b.height+1;
   }
  }
  return int(strips.size());
 }
 Strip& strip(int index){if(index<0 || index>=int(strips.size()))throw std::runtime_error("Invalid strip");return strips[index];}
 // The arrays of hexstrip.Layout and Strip: cell codes and masks, every board's first cell and number of cells, every
 // row's board, and the runs of at most `band` rows, padding rows left out. Returns the number of runs.
 int draw(int index,int band,uint8_t* codes,uint8_t* mask,int32_t* first,float* count,int32_t* owner,int32_t* tiles){
  auto& s=strip(index);if(band<1 || !codes || !mask || !first || !count || !owner || !tiles)throw std::runtime_error("Missing strip buffers");
  sealed=true;const int W=s.width;int at=0,runs=0;
  std::memset(codes,0,size_t(s.height)*W);std::memset(mask,0,size_t(s.height)*W);
  for(int k=0;k<int(s.boards.size());++k){
   const auto& b=s.boards[k];const auto& row=rows[b.row];const uint8_t base=uint8_t(8|(row.remaining==2?64:0));
   const auto seen=shown(b);int cells=0;
   for(int y=0;y<b.height;++y){
    const uint8_t* cell=row.cells+size_t(b.top+y)*row.crop.width+b.left;uint8_t* code=codes+size_t(at+y)*W,*in=mask+size_t(at+y)*W;
    for(int x=0;x<b.width;++x)if(seen[size_t(y)*b.width+x]){code[x]=uint8_t(base|(cell[x]&7)|(cell[x]&24)<<1);in[x]=1;++cells;}
   }
   first[k]=at*W;count[k]=float(std::max(1,cells));
   for(int y=0;y<=b.height;++y)owner[at+y]=k;
   for(int y=0;y<b.height;y+=band,++runs){int32_t* t=tiles+4*int64_t(runs);t[0]=at+y;t[1]=k;t[2]=at;t[3]=at+b.height+1;}
   at+=b.height+1;
  }
  first[s.boards.size()]=at*W;
  if(!runs){std::memset(tiles,0,4*sizeof(int32_t));++runs;}    // an empty run keeps the grids positive
  return runs;
 }
 // `values` holds two logits for every board: the win and the doubt.
 void read(int index,const float* policy,const float* far,const float* values){
  auto& s=strip(index);if(!policy || !far || !values)throw std::runtime_error("Missing strip predictions");
  int64_t at=0;
  for(int k=0;k<int(s.boards.size());++k){
   const auto& b=s.boards[k];if(predictions[b.row])throw std::runtime_error("Duplicate packed row completion");
   decode_board(b,policy+at,s.width,far[k],values[2*k],values[2*k+1]);at+=int64_t(b.height+1)*s.width;
  }
 }
 // The evaluations by row, without logits for a position that could not be encoded.
 const std::vector<feeding::PredictionPtr>& completed()const {
  if(std::find(predictions.begin(),predictions.end(),nullptr)!=predictions.end())throw std::runtime_error("Incomplete packed batch");
  return predictions;
 }
 // Every row's moves with a logit and a value each, in contiguous arrays.
 void outputs(void** out){
  if(!out)throw std::runtime_error("Missing packed outputs");
  completed();
  if(offsets.empty()){
   offsets.push_back(0);
   for(size_t i=0;i<rows.size();++i){const auto& row=rows[i];const auto& p=*predictions[i];
    if(!p.logits.empty())for(auto move:*row.legal){actions.push_back(move.q);actions.push_back(move.r);}
    logits.insert(logits.end(),p.logits.begin(),p.logits.end());values.insert(values.end(),p.logits.size(),p.value);
    offsets.push_back(int64_t(logits.size()));}
  }
  out[0]=offsets.data();out[1]=actions.data();out[2]=logits.data();out[3]=values.data();
 }
};
const std::vector<feeding::PredictionPtr>& predictions(const void* batch){return static_cast<const Batch*>(batch)->completed();}
void decode(void* batch,int row,int inset,const float* policy,float far,float win,float doubt){static_cast<Batch*>(batch)->decode_crop(row,inset,policy,far,win,doubt);}
}

extern "C" {
HX_API void* hxgp_costs_new(){try{return new packing::Costs;}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API void hxgp_costs_free(void* p){delete static_cast<packing::Costs*>(p);}
HX_API int hxgp_costs_learn(void* p,const double* rows,int count){try{auto& c=*static_cast<packing::Costs*>(p);c.learn(rows,count);return c.fitted?2:1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void hxgp_costs_stats(void* p,double* out){auto& c=*static_cast<packing::Costs*>(p);out[0]=c.count;out[1]=c.cell;out[2]=c.launch;out[3]=c.fitted;}
HX_API int hxgp_plan(void* p,void* costs,const int64_t* limits,int count,int step){try{static_cast<packing::Batch*>(p)->plan(*static_cast<packing::Costs*>(costs),limits,count,step);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_plan_rect(void* p,void* costs,const int64_t* limits,int count,int step){try{static_cast<packing::Batch*>(p)->plan(*static_cast<packing::Costs*>(costs),limits,count,step,true);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_plan_rect_steps(void* p,void* costs,const int64_t* limits,int count,int step){try{static_cast<packing::Batch*>(p)->plan(*static_cast<packing::Costs*>(costs),limits,count,step,true,true);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void* hxgp_new(void* const* trees,const int* requests,int count,int merge_cells){try{
 if(count<1 || !trees || !requests)throw std::runtime_error("Invalid packed batch inputs");
 return new packing::Batch(trees,requests,count,merge_cells);
}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API void* hxgp_new_rect(void* const* trees,const int* requests,int count,int merge_cells){try{
 if(count<1 || !trees || !requests)throw std::runtime_error("Invalid packed batch inputs");
 return new packing::Batch(trees,requests,count,merge_cells,true);
}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API void* hxgp_combine(void* const* sources,const int* rows,int count,int merge_cells){try{
 if(!sources || !rows)throw std::runtime_error("Missing snapshot combination");
 return new packing::Batch(sources,rows,count,merge_cells,packing::Batch::Snapshot{});
}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API void hxgp_free(void* p){delete static_cast<packing::Batch*>(p);}
HX_API int hxgp_groups(void* p){return int(static_cast<packing::Batch*>(p)->groups.size());}
HX_API int hxgp_mixed(void* p){return static_cast<packing::Batch*>(p)->mixed;}
HX_API int hxgp_group(void* p,int index,int64_t* out){try{
 if(!out)throw std::runtime_error("Missing packed group output");
 auto& g=static_cast<packing::Batch*>(p)->group(index);if(g.width!=g.side)throw std::runtime_error("Rectangular group requires hxgp_shape");out[0]=g.side;out[1]=int64_t(g.rows.size());return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_shape(void* p,int index,int64_t* out){try{
 if(!out)throw std::runtime_error("Missing packed shape output");
 auto& g=static_cast<packing::Batch*>(p)->group(index);out[0]=g.side;out[1]=g.width;out[2]=int64_t(g.rows.size());return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_pack(void* p,int index,uint8_t* out,int64_t capacity){try{static_cast<packing::Batch*>(p)->pack(index,out,capacity);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_features(void* p,int index,int start,int count,float* out,int64_t capacity){try{static_cast<packing::Batch*>(p)->features(index,start,count,out,capacity);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_decode_split(void* p,int index,int start,int count,const float* policy,const float* far,const float* value){try{static_cast<packing::Batch*>(p)->decode_split(index,start,count,policy,far,value);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_decode(void* p,int index,int start,int count,const float* out,int64_t capacity){try{static_cast<packing::Batch*>(p)->decode(index,start,count,out,capacity);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Rows by index, without canvases. hxgp_crop gives {height, width, remaining placements} of its crop and returns the
// crop's cells a byte each (gumbel_feed.hpp), or null for a row that needs no prediction. Decoding takes a finite policy
// per cell, for a board without the outer `inset` cells on every side, and fails on a completed row.
HX_API int hxgp_rows(void* p){return int(static_cast<packing::Batch*>(p)->rows.size());}
HX_API const uint8_t* hxgp_crop(void* p,int row,int* out){const auto& r=static_cast<const packing::Batch*>(p)->rows[row];
 if(!r.height)return nullptr;
 out[0]=r.crop.height;out[1]=r.crop.width;out[2]=r.remaining;return r.cells;}
HX_API int hxgp_board_decode(void* p,int row,int inset,const float* policy,float far,float value){try{packing::decode(p,row,inset,policy,far,value);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgp_crop_decode(void* p,int row,const float* policy,float far,float value){return hxgp_board_decode(p,row,0,policy,far,value);}
// Strips of the batch, whose boards leave out `inset` cells of a crop on every side and show, with `near`, only the cells within
// 8-inset steps of a stone: hxgp_strips plans them and writes {width, rows, boards} of at most `size`; draw fills one's arrays and
// returns its number of tiles; read takes one's predictions, `values` holding every board's win and doubt logits. As above,
// planning and drawing end with the first submission.
HX_API int hxgp_strips(void* p,int inset,int near,int step,int64_t capacity,int64_t launch,int32_t* out,int size){try{
 auto& b=*static_cast<packing::Batch*>(p);const int n=b.cut(inset,near!=0,step,capacity,launch);
 if(n>size || (n && !out))throw std::runtime_error("Too many strips");
 for(int i=0;i<n;++i){auto& s=b.strips[i];out[3*i]=s.width;out[3*i+1]=s.height;out[3*i+2]=int(s.boards.size());}
 return n;
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxgp_strip_draw(void* p,int index,int band,uint8_t* codes,uint8_t* mask,int32_t* first,float* count,int32_t* owner,int32_t* tiles){try{return static_cast<packing::Batch*>(p)->draw(index,band,codes,mask,first,count,owner,tiles);}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxgp_strip_read(void* p,int index,const float* policy,const float* far,const float* values){try{static_cast<packing::Batch*>(p)->read(index,policy,far,values);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Launch a sequence of CUDA kernels on a stream: `launch` is the driver's cuLaunchKernel, whose context is current. One of a
// step's two grid sides is fixed, the other is sizes[measure]/unit rounded up. Returns the driver's error code.
struct Step { void* function;void** parameters;int32_t fixed,axis,measure,unit,block,reserved; };
HX_API int hxgp_launch(void* launch,void* stream,const Step* steps,int count,const int32_t* sizes){
 auto run=reinterpret_cast<int(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>(launch);
 for(int i=0;i<count;++i){auto& s=steps[i];const unsigned n=unsigned((sizes[s.measure]+s.unit-1)/s.unit);
  const int code=run(s.function,s.axis?unsigned(s.fixed):n,s.axis?n:unsigned(s.fixed),1,unsigned(s.block),1,1,0,stream,s.parameters,nullptr);
  if(code)return code;}
 return 0;
}
// Borrowed output buffers remain valid until hxgp_free. No tree is accessed by decoding.
HX_API int hxgp_outputs(void* p,void** out){try{static_cast<packing::Batch*>(p)->outputs(out);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// The doubt of every row (feeding::Prediction).
HX_API int hxgp_doubts(void* p,double* out){try{for(const auto& row:packing::predictions(p))*out++=row->doubt;return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
}
