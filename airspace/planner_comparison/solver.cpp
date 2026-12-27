// Airspace comparison. Costs remain in seconds, joules and integrated exposure
// until the query supplies three coefficients (preference divided by OD scale).
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>
#include <limits>
#include <numeric>
#include <cstdint>
using namespace std;
constexpr double INF=numeric_limits<double>::infinity();
struct P{double x,y,z;};
struct Cost{double t=0,e=0,r=0;};
inline double score(const Cost &a,const double *w){return a.t*w[0]+a.e*w[1]+a.r*w[2];}
struct Grid{
    int rows=0,cols=0;double x0,y0,dx,dy;
    const double* a;
    void set(const double* d,const double* p){
        rows=(int)d[0];cols=(int)d[1];x0=d[2];y0=d[3];dx=d[4];dy=d[5];a=p;
    }
    inline double get(double x,double y,double *gx=nullptr,double *gy=nullptr)const{
        if(!rows){if(gx){*gx=0;*gy=0;}return 0;}
        double u=(x-x0)/dx,v=(y-y0)/dy;
        double i=clamp(u,0.,double(cols-1)),j=clamp(v,0.,double(rows-1));
        int k=min((int)i,cols-2),h=min((int)j,rows-2);
        i-=k;j-=h;
        const double* p=a+h*cols+k;
        double b=p[0]+i*(p[1]-p[0]),c=p[cols]+i*(p[cols+1]-p[cols]);
        if(gx){
            *gx=(u!=k+i)?0.:((1-j)*(p[1]-p[0])+j*(p[cols+1]-p[cols]))/dx;
            *gy=(v!=h+j)?0.:(c-b)/dy;
        }
        return b+(c-b)*j;
    }
};
struct Env{
    Grid risk,dem;
    double wx,wy,step,vmax,rmin;
    void setup(const double *d,const double* r,const double* g){
        risk.set(d,r);dem.set(d+6,g);wx=d[12];wy=d[13];step=d[14];
        vmax=15.+hypot(wx,wy);rmin=d[15];
    }
    // Bilinear terrain along each line in one cell is quadratic. Add the
    // linear change in AGL before finding extrema in absolute elevation.
    static inline void rise(double a,double b,double m,double& asc,double& desc){
        double v=2*(a+b-2*m),u=b-a-v;
        double t=abs(v)>1.e-9?-u/(2*v):0.;
        double y=(t>0.&&t<1.)?a+t*(v*t+u):b;
        asc+=max(0.,y-a)+max(0.,b-y);
        desc+=max(0.,a-y)+max(0.,y-b);
    }
    inline void edge(P a,P b,Cost &ab,Cost &ba,double *raw=nullptr)const{
        double x=b.x-a.x,y=b.y-a.y,z=b.z-a.z,L=hypot(x,y);
        double t=0,s=0,up=0,down=0,r=0;
        if(L>1.e-10){
            double p=(x*wx+y*wy)/L,c=(x*wy-y*wx)/L,q=sqrt(225-c*c);
            t=L/(q+p);s=L/(q-p);
            int n=max(1,(int)ceil(L/step));
            // small fixed buffer for lattice edges; larger paths use a vector
            double arr[128];vector<double> big;
            double* tab=arr;
            if(n>30){big.resize(4*n+24);tab=big.data();}
            int count=0;
            for(int i=0;i<=n;++i)tab[count++]=(double)i/n;
            if(dem.rows){
                auto cross=[&](double l,double d,double base,double spacing){
                    if(abs(d)<1.e-9)return;
                    double p=(l-base)/spacing,v=(l+d-base)/spacing;
                    for(int i=(int)ceil(min(p,v));i<=floor(max(p,v));++i){
                        double t=(base+i*spacing-l)/d;
                        if(t>0&&t<1)tab[count++]=t;
                    }
                };
                cross(a.x,x,dem.x0,dem.dx);cross(a.y,y,dem.y0,dem.dy);
                sort(tab,tab+count);
            }else{up=max(z,0.);down=max(-z,0.);}
            double prev=0,r0=risk.get(a.x,a.y)*(1.-.012*(a.z-20.));
            double h0=dem.get(a.x,a.y)+a.z;
            for(int i=1;i<count;++i){
                double u=tab[i];
                if(u<=prev)continue;
                double X=a.x+x*u,Y=a.y+y*u,Z=a.z+z*u;
                double r1=risk.get(X,Y)*(1.-.012*(Z-20.));
                r+=.5*(r0+r1)*L*(u-prev);
                if(dem.rows){
                    double m=.5*(prev+u),h1=dem.get(X,Y)+Z;
                    rise(h0,h1,dem.get(a.x+x*m,a.y+y*m)+a.z+z*m,up,down);
                    h0=h1;
                }
                r0=r1;prev=u;
            }
        }else{up=max(z,0.);down=max(-z,0.);}
        ab={t+up/3+down/2,1000*t+410*up+335*down,r};
        ba={s+down/3+up/2,1000*s+410*down+335*up,r};
        if(raw){raw[0]=up;raw[1]=down;raw[2]=t;raw[3]=L;}
    }
    double bound(P a,P b,const double *w) const{
        double len=hypot(a.x-b.x,a.y-b.y);
        double dz=a.z+dem.get(a.x,a.y)-dem.get(b.x,b.y);
        return len*((w[0]+1000*w[1])/vmax+.4*rmin*w[2])
                 +max(20.,dz)*(.5*w[0]+335*w[1]);
    }
};
struct Arc{int v,rev;Cost cost;};
struct Q {
    double f,g;int u;
    bool operator<(const Q& b)const{
        return f>b.f || (f==b.f && (g<b.g || (g==b.g && u>b.u)));
    }
};
using Heap=priority_queue<Q>;
struct Labels{
    vector<double> dist;vector<int> parent,tag;int stamp=0;
    void size(int n){dist.resize(n);parent.resize(n);tag.resize(n);}
    void clear(){++stamp;}
    inline double get(int i)const{return tag[i]==stamp?dist[i]:INF;}
    inline void put(int i,double c,int p){tag[i]=stamp;dist[i]=c;parent[i]=p;}
};
struct Graph{
    Env *env;
    int n,nb;bool low;
    vector<P> p;
    vector<int> offset;
    vector<Arc> arc;
    Labels d[2];
    Graph(Env *e,int n0,const P *a,int m,const int *pairs,int t,const double *points,int c,const int *terms)
        :env(e),n(n0+t),nb(n0),low(t==0),p(a,a+n0),offset(n+1){
        for(int k=0;k<t;++k)p.push_back({points[k*2],points[k*2+1],0.});
        for(int k=0;k<2*m;++k)offset[pairs[k]+1]++;
        for(int k=0;k<c;++k){offset[nb+terms[2*k]+1]++;offset[terms[2*k+1]+1]++;}
        partial_sum(offset.begin(),offset.end(),offset.begin());
        auto write=offset;arc.resize(offset[n]);
        for(int k=0;k<m+c;++k){
            int i=k<m?pairs[2*k]:nb+terms[2*(k-m)];
            int j=k<m?pairs[2*k+1]:terms[2*(k-m)+1];
            P a=p[i],b=p[j];Cost ab,ba;
            if(k>=m)a.z=b.z;
            env->edge(a,b,ab,ba);
            if(k>=m){ab.t+=a.z/3;ab.e+=410*a.z;ba.t+=a.z/2;ba.e+=335*a.z;}
            int f=write[i]++,r=write[j]++;
            arc[f]={j,r,ab};arc[r]={i,f,ba};
        }
        d[0].size(low?arc.size()+1:n);d[1].size(low?1:n);
    }
    // Directed costs. Reverse expansion always uses the cost of the forward arc.
    double bi(int start,int goal,const double *w,vector<int>& path,int* expanded){
        Heap q[2];d[0].clear();d[1].clear();
        for(int s:{0,1}){
            int v=s?goal:start;d[s].put(v,0.,-1);q[s].push({0.,0.,v});
        }
        double best=INF;int mid=-1;
        while(!q[0].empty()&&!q[1].empty()){
            if(q[0].top().g+q[1].top().g>=best)break;
            int s=q[0].top().g>q[1].top().g;
            if(q[0].top().g==q[1].top().g)s=q[0].size()>q[1].size();
            Q node=q[s].top();q[s].pop();
            int u=node.u;
            if(node.g!=d[s].get(u))continue;
            ++expanded[s];
            for(int h=offset[u];h<offset[u+1];++h){
                auto &a=arc[h];int v=a.v;
                if(v>=nb&&v!=(s?start:goal))continue;
                double g=node.g+score(s?arc[a.rev].cost:a.cost,w);
                if(g>=d[s].get(v))continue;
                d[s].put(v,g,u);q[s].push({g,g,v});
                double both=g+d[1-s].get(v);
                if(both<best){best=both;mid=v;}
            }
        }
        if(mid<0)return INF;
        for(int i=mid;i>=0;i=d[0].parent[i])path.push_back(i);
        reverse(path.begin(),path.end());
        for(int i=d[1].parent[mid];i>=0;i=d[1].parent[i])path.push_back(i);
        return best;
    }
    bool radius(int i,int j,int k)const{
        if(i==k)return false;
        double dx=p[j].x-p[i].x,dy=p[j].y-p[i].y,ex=p[k].x-p[j].x,ey=p[k].y-p[j].y;
        return 2*abs(dx*ey-dy*ex)<=(.1+1.e-9)*hypot(dx,dy)*hypot(ex,ey)*hypot(dx+ex,dy+ey);
    }
    double astar(int start,int goal,const double *w,double eps,vector<int>& path,int *expanded){
        // The exact corridor geometry needs an incoming-edge state. Open-air
        // turns are constrained on the optimized curve, for both open planners.
        Heap q;auto& a=d[0];a.clear();int dummy=(int)arc.size();
        int st=low?dummy:start;
        double g0=low?(20./3*w[0]+8200*w[1]):0.;
        a.put(st,g0,-1);q.push({g0,g0,st});
        while(!q.empty()){
            Q node=q.top();q.pop();int key=node.u;
            if(node.g!=a.get(key))continue;
            int u=low?(key==dummy?start:arc[key].v):key;
            ++expanded[0];
            if(u==goal){
                for(int i=key;i>=0;i=a.parent[i])path.push_back(low?(i==dummy?start:arc[i].v):i);
                reverse(path.begin(),path.end());
                return node.g+(low?10*w[0]+6700*w[1]:0.);
            }
            for(int h=offset[u];h<offset[u+1];++h){
                auto &edge=arc[h];int v=edge.v;
                if(!low && ((v>=nb && v!=goal)||(v<nb && p[v].z!=70.)))continue;
                if(low&&key!=dummy&&!radius(arc[arc[key].rev].v,u,v))continue;
                int next=low?h:v;
                double g=node.g+score(edge.cost,w);
                if(g>=a.get(next))continue;
                double bound=(!low&&v==goal)?0.:env->bound(p[v],p[goal],w);
                a.put(next,g,key);q.push({g+eps*bound,g,next});
            }
        }
        return INF;
    }
};
extern "C" {
Env* setup(const double *par,const double *r,const double *t){
    auto e=new Env;e->setup(par,r,t);return e;
}
void drop_env(Env* e){delete e;}
Graph* graph(Env *e,int n,const P *a,int m,const int *ij,int t,const double *p,int c,const int *uv){
    return new Graph(e,n,a,m,ij,t,p,c,uv);
}
void drop(Graph* g){delete g;}
int solve(Graph *g,int u,int v,const double* w,double eps,int maxn,P* out,double* cost,int* expanded){
    vector<int> path;
    if(!g->low){u+=g->nb;v+=g->nb;}
    *cost=eps==0.?g->bi(u,v,w,path,expanded):g->astar(u,v,w,eps,path,expanded);
    if(path.empty())return 0;
    if(path.size()+4>maxn)return -1;
    int l=0;
    if(g->low){
        P a=g->p[u],b=g->p[v];a.z=b.z=0.;out[l++]=a;
        for(int i:path)out[l++]=g->p[i];
        out[l++]=b;
    }else{
        out[l++]=g->p[u];out[l++]={g->p[u].x,g->p[u].y,g->p[path[1]].z};
        for(size_t i=1;i+1<path.size();++i)out[l++]=g->p[path[i]];
        out[l++]={g->p[v].x,g->p[v].y,g->p[path[path.size()-2]].z};out[l++]=g->p[v];
    }
    return l;
}
void evaluate(Env *e,int n,const P* pts,double *out){
    fill(out,out+7,0.);
    for(int i=1;i<n;i++){
        Cost a,b;double d[4];e->edge(pts[i-1],pts[i],a,b,d);
        out[0]+=a.t;out[1]+=a.e;out[2]+=a.r;
        for(int j=0;j<4;++j)out[j+3]+=d[j];
    }
}
}
// Differentiable sampled objective for optimization only. Final scoring uses
// evaluate() with the full terrain sampling and the hard geometric checks.
extern "C" double smooth_loss(Env *e,int n,const P *p,const double* w,
      const double* dim,const double *field,P *grad){
    int rows=(int)dim[0],cols=(int)dim[1];
    double a=w[0]+1000*w[1],b=w[0]/3+410*w[1],c=w[0]/2+335*w[1];
    double val=b*p[0].z+c*p[n-1].z;
    fill(grad,grad+n,P{});
    grad[0].z=b;grad[n-1].z=c;
    double px=0,py=0,pr=0,rx=0,ry=0,rz=0,ph=0;
    for(int j=0;j<n;++j){
        double x=p[j].x,y=p[j].y,z=p[j].z;
        double tx,ty,qx,qy;
        double h=e->dem.get(x,y,&tx,&ty)+z;
        double risk=e->risk.get(x,y,&qx,&qy),fac=1.-.012*(z-20.);
        double r=risk*fac,qz=-.012*risk;qx*=fac;qy*=fac;
        if(j>0){
            double dx=x-p[j-1].x,dy=y-p[j-1].y;
            double L=hypot(dx,dy),u=dx*e->wx+dy*e->wy,m=225-e->wx*e->wx-e->wy*e->wy;
            double sr=sqrt(m*L*L+u*u+1.e-15);
            double rbar=(r+pr)*.5;
            val+=a*(sr-u)/m+w[2]*L*rbar;
            double sx=a*((m*dx+u*e->wx)/sr-e->wx)/m+w[2]*rbar*dx/max(1.e-10,L);
            double sy=a*((m*dy+u*e->wy)/sr-e->wy)/m+w[2]*rbar*dy/max(1.e-10,L);
            double change=h-ph,vd=change>1.e-8?b:(change< -1.e-8?-c:0.);
            val+=max(change,0.)*b+max(-change,0.)*c;
            double u0=.5*w[2]*L;
            grad[j].x+=sx+vd*tx+u0*qx;grad[j].y+=sy+vd*ty+u0*qy;grad[j].z+=vd+u0*qz;
            grad[j-1].x+=-sx-vd*px+u0*rx;grad[j-1].y+=-sy-vd*py+u0*ry;grad[j-1].z+=-vd+u0*rz;
        }
        px=tx;py=ty;rx=qx;ry=qy;rz=qz;pr=r;ph=h;
        if(j==0||j==n-1)continue;
        double xx=clamp((x-dim[2])/10.,0.,cols-1.),yy=clamp((y-dim[3])/10.,0.,rows-1.);
        double zz=clamp((z-20.)/10.,0.,5.);
        int col=min((int)xx,cols-2),row=min((int)yy,rows-2),l=min(4,(int)zz);
        xx-=col;yy-=row;zz-=l;
        double v[2],gx[2],gy[2];
        for(int k=0;k<2;k++){
            auto f=field+(l+k)*rows*cols+row*cols+col;
            double side=f[0]+(f[1]-f[0])*xx,top=f[cols]+(f[cols+1]-f[cols])*xx;
            v[k]=side*(1-yy)+top*yy;
            gx[k]=(1-yy)*(f[1]-f[0])+yy*(f[cols+1]-f[cols]);
            gy[k]=top-side;
        }
        double viol=(1-zz)*v[0]+zz*v[1];
        double penalty=.12*viol;
        val+=penalty*viol;
        grad[j].x+=.2*penalty*((1-zz)*gx[0]+zz*gx[1]);
        grad[j].y+=.2*penalty*((1-zz)*gy[0]+zz*gy[1]);
        grad[j].z+=.2*penalty*(v[1]-v[0]);
    }
    // Weak second-difference penalty, no replacement for the curvature test.
    for(int j=1;j<n-1;++j){
        double x=p[j-1].x+p[j+1].x-2*p[j].x,y=p[j-1].y+p[j+1].y-2*p[j].y;
        double z=p[j-1].z+p[j+1].z-2*p[j].z;
        double lam=.000025;
        val+=lam*(x*x+y*y+z*z);
        for(int k=-1;k<=1;k++){
            double mult=(k==0?-4.:2.)*lam;
            grad[j+k].x+=mult*x;grad[j+k].y+=mult*y;grad[j+k].z+=mult*z;
        }
    }
    return val;
}
// Certify the curvature of each horizontal rational quadratic span. For a
// homogeneous polynomial H=(X,Y,W), k=|det(H,H',H'')| W^3 / |W(X',Y')-W'(X,Y)|^3.
// The determinant is constant. Bernstein bounds on the numerator and the
// projected derivative on subdivided intervals enclose k between samples.
static P mid(P a,P b){return {0.5*(a.x+b.x),0.5*(a.y+b.y),0.5*(a.z+b.z)};}
static bool bound_span(P a,P b,P c,double det,int depth){
    P d=mid(a,b),e=mid(b,c),m=mid(d,e);
    double length=hypot(m.x,m.y);
    if(length<1.e-12)return false;
    auto dot=[&](P q){return (q.x*m.x+q.y*m.y)/length;};
    double lo=min({dot(a),dot(b),dot(c)}),hi=max({a.z,b.z,c.z});
    if(lo>1.e-12 && det*hi*hi*hi<=.1*lo*lo*lo)return true;
    if(depth==0 || det*m.z*m.z*m.z>.1*length*length*length)return false;
    return bound_span(a,d,m,det,depth-1)&&bound_span(m,e,c,det,depth-1);
}
extern "C" int certified(int n,const P *s){
    for(int i=0;i<n;++i){
        P p=s[2*i],q=s[2*i+1],r=s[2*i+2];
        double x=p.x/p.z,y=p.y/p.z;
        q.x-=x*q.z;q.y-=y*q.z;r.x-=x*r.z;r.y-=y*r.z;
        double ax=2*r.x-4*q.x,ay=2*r.y-4*q.y,az=2*(p.z+r.z)-4*q.z;
        double bx=r.x-ax,by=r.y-ay,bz=r.z-p.z-az;
        double det=abs(2*p.z*(bx*ay-by*ax));
        P a{p.z*bx,p.z*by,p.z};
        P b{p.z*(bx+ax),p.z*(by+ay),p.z+.5*bz};
        P c{p.z*(bx+2*ax)+ax*bz-bx*az,p.z*(by+2*ay)+ay*bz-by*az,r.z};
        if(!bound_span(a,b,c,det,18))return 0;
    }
    return 1;
}
