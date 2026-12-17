// Euclidean capsule vs finite normal segment. Axis-aligned tree over ray tiles.
#include <vector>
#include <cmath>
#include <algorithm>
struct V {
 double x,y,z;
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator*(double s)const{return {s*x,s*y,s*z};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
};
struct Line { V a,b; };
double sat(double v){return std::min(1.,std::max(0.,v));}
double dist2(Line a,Line b){
 const V u=a.b-a.a,v=b.b-b.a,r=a.a-b.a;
 const double A=u.dot(u),B=u.dot(v),C=v.dot(v),D=u.dot(r),E=v.dot(r);
 const double den=A*C-B*B;
 double x=den>1e-14*A*C?sat((B*E-C*D)/den):0;
 double y=C>0?(B*x+E)/C:0;
 if(y<=0){y=0;x=A>0?sat(-D/A):0;}
 if(y>=1){y=1;x=A>0?sat((B-D)/A):0;}
 V delta=r+u*x-v*y;
 return delta.dot(delta);
}
struct Box{
 V lo={1e20,1e20,1e20},hi={-1e20,-1e20,-1e20};
 void add(V p){
  lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
  hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
 }
 bool overlaps(const Box& b)const{
  return lo.x<=b.hi.x&&lo.y<=b.hi.y&&lo.z<=b.hi.z&&hi.x>=b.lo.x&&hi.y>=b.lo.y&&hi.z>=b.lo.z;
 }
};
struct Node { Box box; int a=0,b=0,first=0,last=0; };
struct Tree{
 int n;
 std::vector<Line> lines;
 std::vector<Node> nodes;
 std::vector<int> idx;
 int build(int x,int y,int w,int h){
  int k=nodes.size();nodes.emplace_back();
  if(w*h<=6){
   nodes[k].first=idx.size();
   for(int j=y;j<y+h;j++) for(int i=x;i<x+w;i++){
    int s=j*n+i;idx.push_back(s);
    nodes[k].box.add(lines[s].a);nodes[k].box.add(lines[s].b);
   }
   nodes[k].last=idx.size();
  }else{
   int a=w>=h?build(x,y,w/2,h):build(x,y,w,h/2);
   int b=w>=h?build(x+w/2,y,w-w/2,h):build(x,y+h/2,w,h-h/2);
   nodes[k].a=a;nodes[k].b=b;nodes[k].box=nodes[a].box;
   nodes[k].box.add(nodes[b].box.lo);nodes[k].box.add(nodes[b].box.hi);
  }
  return k;
 }
 void hit(int k,Line seg,const Box& box,double rr,unsigned char *out)const{
  const Node& node=nodes[k];
  if(!node.box.overlaps(box))return;
  if(node.a){
   hit(node.a,seg,box,rr,out);hit(node.b,seg,box,rr,out);
  }else for(int j=node.first;j<node.last;j++){
   int s=idx[j];if(!out[s]&&dist2(seg,lines[s])<=rr)out[s]=1;
  }
 }
};
extern "C" Tree* make_tree(int n,Line *lines){
 Tree *t=new Tree();t->n=n;t->lines.assign(lines,lines+n*n);t->build(0,0,n,n);return t;
}
extern "C" void destroy_tree(Tree *t){delete t;}
extern "C" void measure(Tree *t,int m,Line *seg,double r,unsigned char *out){
 V offset={r,r,r};
 for(int i=0;i<m;i++){
  Box b;b.add(seg[i].a);b.add(seg[i].b);b.lo=b.lo-offset;b.hi=b.hi+offset;
  t->hit(0,seg[i],b,r*r,out);
 }
}
