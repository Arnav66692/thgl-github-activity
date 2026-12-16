#include "common.hpp"

int main(int argc, char** argv) {
    check(argc==4, "baseline train_count val_count batch_size");
    U n=std::stoul(argv[1]), m=std::stoul(argv[2]);
    auto edges=load<Edge>("work/edges.bin", n+m);
    auto neg=load<Neg>("work/val.neg", m);
    check(edges[n-1].time < edges[n].time, "cut in group");
    Pairs history;
    U batch=std::stoul(argv[3]), observed=0;
    check(batch>=1, "batch size");
    for (U i=n; i<n+m;) {
        U j=end_group(edges,i);
        for (U k=i; k<j; ++k) {
            // Only complete batches and strictly earlier events can enter memory.
            U limit=std::min(i,n+((k-n)/batch)*batch);
            while (observed<limit) {
                auto past=edges[observed++];
                history.add(past.src,past.dst,past.time);
            }
            auto e=edges[k];
            uint8_t pred[K+1];
            pred[0]=history.lookup(e.src,e.dst).count>0;
            for (U h=0; h<K; ++h) pred[h+1]=history.lookup(e.src,neg[k-n][h]).count>0;
            emit(pred,K+1);
        }
        i=j;
    }
    std::cerr << "directed pairs " << history.used << "\n";
}
