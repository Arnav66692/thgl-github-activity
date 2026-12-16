#include "history.hpp"
#include <random>
#include <tuple>

#ifdef COMPILED
#include "scoring.hpp"
#endif

static bool less_edge(const Edge& x, const Edge& y) {
    return std::tie(x.src,x.rel,x.dst)<std::tie(y.src,y.rel,y.dst);
}


int main(int argc, char** argv) {
    check(argc==7 || (argc==2 && std::string(argv[1])=="confirm"),"replay train|sample|score train_count val_count test_count stride seed");
    std::string mode=argv[1];
#ifdef COMPILED
    if (mode=="confirm") {
        Scorer pipeline;
        Row row{};
        while (fread(row.values,sizeof(float),121,stdin)==121) pipeline.push(row);
        check(!ferror(stdin), "reading parity features");
        pipeline.flush();
        return 0;
    }
#endif
    check(argc==7,"argument count");
    U n=std::stoul(argv[2]), m=std::stoul(argv[3]), test=std::stoul(argv[4]);
    U stride=std::stoul(argv[5]), seed=std::stoul(argv[6]);
    bool train=mode=="train", score=mode=="score";
    check((train || score || mode=="sample") && stride>0 && n>0,"mode or sizes");
#ifdef COMPILED
    check(score, "score mode required");
    check(!test || (stride==1 && RUNS==5), "all five full models required");
    Scorer scorer;
#else
    check(!test && !score, "development extraction only");
#endif
    if (train) m=0;
    auto edges=load<Edge>(test ? "work/test_edges.bin" : "work/edges.bin",n+m+test);
    if (m) check(edges[n-1].time<edges[n].time,"train boundary");
    if (test) check(edges[n+m-1].time<edges[n+m].time,"val boundary");
    Graph graph(load<uint8_t>("work/types.bin",N));
    std::vector<Neg> neg;
    std::array<std::vector<U>,4> pool;
    if (train) {
        U max_id=0;
        for (auto &e:edges) max_id=std::max({max_id,e.src,e.dst});
        for (U u=0; u<=max_id; ++u) pool[graph.type[u]].push_back(u);
    } else neg=load<Neg>(test ? "work/test.neg" : "work/val.neg",test ? test : m);
    std::mt19937 gen(seed);
    U queries=0;
    // Keep official query order, canonicalize only the post-prediction updates.
    U start=train ? n/2 : (test ? n+m : n);
    for (U i=0;i<edges.size();) {
        U j=end_group(edges,i);
        for (U k=std::max(start,i); k<j; ++k) {
            if (stride>1 && mix(Key(k)+(Key(seed)<<32)) % stride != 0) continue;
            auto [t,u,v,r]=edges[k];
            ++queries;
            if (score && queries%250000==0) std::cerr << "processed " << queries << "\n";
            U tails[K+1]={v};
            U count=train ? 4 : K+1;
            if (!train) {
                const auto &row=neg[k-start];
                std::copy(row.begin(),row.end(),tails+1);
            } else {
                const auto &p=pool[graph.type[v]];
                for (U a=1;a<count;++a) {
                    for (;;) {
                        // Uniform without replacement; exclude all simultaneous positives.
                        U b=gen();
                        if (b < ((Key(1)<<32)%p.size())) continue;
                        U z=p[b%p.size()];
                        if (std::find(tails,tails+a,z)!=tails+a) continue;
                        bool conflict=false;
                        for (U h=i;h<j;++h) {
                            auto &e=edges[h];
                            if (e.src==u && e.rel==r && e.dst==z) { conflict=true; break; }
                        }
                        if (!conflict) { tails[a]=z; break; }
                    }
                }
            }
            for (U a=0;a<count;++a) {
                Row x=graph.features(t,u,tails[a],r);
#ifdef COMPILED
                scorer.push(x);
#else
                emit(x.values,x.n);
#endif
            }
        }
        std::sort(edges.begin()+i,edges.begin()+j,less_edge);
        graph.update(edges,i,j);
        i=j;
    }
#ifdef COMPILED
    scorer.flush();
#endif
    std::cerr << mode << " queries " << queries << " pair records " << graph.pairs.used << "\n";
}
