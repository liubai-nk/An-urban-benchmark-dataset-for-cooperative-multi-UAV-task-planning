// Single-threaded exact searches on the precomputed, discrete flight graphs.
// A label for an open-air vertex includes its previous horizontal edge. A vertical
// move keeps that edge, even if a different altitude is chosen at the next turn.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
static constexpr double INF=numeric_limits<double>::infinity();
struct Arc {
    int u,v;
    unsigned mask;
    bool corridor;
    double w[3];
};
struct Entry {
    double f,g;
    int key;
    bool operator<(const Entry& b)const {
        if(f!=b.f) return f>b.f;
        if(g!=b.g) return g<b.g;
        return key>b.key;
    }
};
struct Result {
    vector<int> path;
    double cost=INF;
    int expanded=0;
};
struct Router {
    int n,m,stride,serial=0;
    vector<double> xy;
    vector<Arc> arcs;
    vector<vector<int>> out,turns,low,corner;
    vector<unsigned char> up;
    vector<double> best,heur;
    vector<int> stamp,parent;
    double omega[6];
    double vertical[3];
    Router(int n,int edges,const double* coords,const int* a,const int* b,
      const unsigned char* levels,const unsigned char* corridors,const unsigned char* rise,
      const double* costs,const double* factors,const double* verticalCost):
        n(n),m(edges*2),stride(2*edges+1),xy(coords,coords+2*n),out(n),turns(m),low(n),corner(m),
        up(rise,rise+n),best(7*stride),heur(n),stamp(7*stride),parent(7*stride) {
        copy(factors,factors+6,omega);
        copy(verticalCost,verticalCost+3,vertical);
        for(int j=0;j<edges;++j) for(int d=0;d<2;++d){
            int u=d?b[j]:a[j],v=d?a[j]:b[j];
            const double* c=costs+(d*edges+j)*3;
            int e=(int)arcs.size();
            arcs.push_back({u,v,levels[j],corridors[j]!=0,{c[0],c[1],c[2]}});
            out[u].push_back(e);
            if(corridors[j] && (levels[j]&1))low[u].push_back(e);
        }
        // The circumcircle formula and angle tolerance are those of shortest_paths.py.
        for(int e=0;e<m;++e){
            int i=arcs[e].u,j=arcs[e].v;
            double dx=xy[2*j]-xy[2*i],dy=xy[2*j+1]-xy[2*i+1];
            for(int next:out[j]){
                int k=arcs[next].v;
                double ex=xy[2*k]-xy[2*j],ey=xy[2*k+1]-xy[2*j+1];
                double prod=hypot(dx,dy)*hypot(ex,ey);
                bool sharp=prod>1e-9 && (dx*ex+dy*ey)/prod < sqrt(.5)-1e-9;
                if(i==k)continue;
                double denom=prod*hypot(dx+ex,dy+ey);
                if(denom>1e-9 && 2*abs(dx*ey-dy*ex)/denom>0.1+1e-9)continue;
                // The 10 m radius applies everywhere. A junction turn between two
                // annotated corridor arcs at 20 m uses the same rule in both
                // representations. Only open-grid turns have the extra 45° limit.
                if(sharp){
                    if(arcs[e].corridor && arcs[next].corridor && (arcs[e].mask&arcs[next].mask&1u))
                        corner[e].push_back(next);
                }else turns[e].push_back(next);
            }
        }
    }
    // Reverse distances on a projection that relaxes turns and altitude consistency.
    // Every permitted transition costs at least its projection. Count this work
    // inside every timed query. For the small corridor graph use zero heuristic.
    void lower_bound(int goal,int metric,bool fixedHigh){
        fill(heur.begin(),heur.end(),INF);
        priority_queue<Entry> q;
        heur[goal]=0;
        q.push({0.,0.,goal});
        while(!q.empty()){
            const auto s=q.top();q.pop();
            if(s.g!=heur[s.key])continue;
            for(int a:out[s.key]){
                const auto& e=arcs[a^1];
                if(fixedHigh && !(e.mask&32u))continue;
                double g=s.g+e.w[metric]*(metric==2?omega[5]:1.);
                if(g<heur[e.u]){heur[e.u]=g;q.push({g,g,e.u});}
            }
        }
    }
    // mode 0 is the annotated centreline graph, 1 fixes 70 m, 2 allows all six levels.
    Result search(int start,int goal,int metric,int mode){
        Result res;
        ++serial;
        if(mode)lower_bound(goal,metric,mode==1);
        priority_queue<Entry> queue;
        auto push=[&](int key,int prev,double g,int u){
            if(stamp[key]==serial && best[key]<=g)return;
            stamp[key]=serial;best[key]=g;parent[key]=prev;
            queue.push({mode?g+heur[u]:g,g,key});
        };
        // Each upward metre also prepays one metre of descent. Since both ends
        // are at ground level, total AGL ascent equals total AGL descent. DEM
        // ascent and descent are extra and already included in directed edge costs.
        int z0=mode==1?5:0,z1=mode==0?0:5;
        for(int z=z0;z<=z1;++z)push(z*stride+m,-1,(20.+10.*z)*vertical[metric],start);
        while(!queue.empty()){
            Entry s=queue.top();queue.pop();
            int key=s.key;
            if(best[key]!=s.g)continue;
            // Block 6 is at 20 m immediately after a vertical move. It
            // retains the incoming direction but does not grant a corridor
            // junction turn until a 20 m corridor edge has been traversed.
            int block=key/stride;
            int z=block==6?0:block;
            int arc=key%stride;
            int u=arc==m?start:arcs[arc].v;
            ++res.expanded;
            if(u==goal){
                res.cost=s.g;
                for(int k=key;k!=-1;k=parent[k]){
                    int e=k%stride;
                    int vertex=e==m?start:arcs[e].v;
                    res.path.push_back((k/stride==6?0:k/stride)*n+vertex);
                }
                reverse(res.path.begin(),res.path.end());
                return res;
            }
            auto advance=[&](int e){
                const auto& edge=arcs[e];
                if(!(edge.mask&(1u<<z)) || (!mode && !edge.corridor))return;
                double g=s.g+edge.w[metric]*(metric==2?omega[z]:1.);
                push(z*stride+e,key,g,edge.v);
            };
            if(arc==m){
                for(int e:(mode?out[u]:low[u]))advance(e);
            }else{
                for(int e:turns[arc])advance(e);
                if(block==0)for(int e:corner[arc])advance(e);
            }
            if(mode==2){
                if(z>0 && (up[u]&(1u<<(z-1))))push((z==1?6:z-1)*stride+arc,key,s.g,u);
                if(z<5 && (up[u]&(1u<<z)))push((z+1)*stride+arc,key,s.g+10*vertical[metric],u);
            }
        }
        return res;
    }
};
extern "C" {
Router* init_graph(int n,int m,const double* xy,const int* a,const int* b,
      const unsigned char* mask,const unsigned char* corr,const unsigned char* up,
      const double* cost,const double* weights,const double* vertical){
    return new Router(n,m,xy,a,b,mask,corr,up,cost,weights,vertical);
}
void free_graph(Router* r){delete r;}
// Includes both searches and layer selection for Dual. Excludes output copying.
int run_query(Router* r,int start,int goal,int metric,int is3d,int capacity,
           int* path,double* costs,int* lens,int* counts,int64_t* elapsed_ns){
    auto before=Clock::now();
    Result a=r->search(start,goal,metric,is3d?2:0);
    Result b;
    if(!is3d) b=r->search(start,goal,metric,1);
    int selected=(b.cost<a.cost)?1:0;
    const auto& route=selected?b:a;
    auto stop=Clock::now();
    *elapsed_ns=chrono::duration_cast<chrono::nanoseconds>(stop-before).count();
    if(route.path.empty())selected=-1;
    if((int)(a.path.size()+b.path.size())>capacity)return -2;
    copy(a.path.begin(),a.path.end(),path);copy(b.path.begin(),b.path.end(),path+a.path.size());
    costs[0]=a.cost;costs[1]=b.cost;lens[0]=a.path.size();lens[1]=b.path.size();
    counts[0]=a.expanded;counts[1]=b.expanded;
    return selected;
}
}
