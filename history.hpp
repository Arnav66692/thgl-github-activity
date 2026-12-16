#pragma once
#include "common.hpp"

constexpr U OPEN[] = {0, 0, 0, 4};
constexpr U CLOSE[] = {2, 0, 0, 6};
constexpr U REOPEN[] = {13, 0, 0, 11};
inline bool item(U type) { return type==0 || type==3; }
inline float age(U now, U then) { return then ? float(now-then) : 1e8f; }
inline float ratio(U a, U b) { return float(a)/std::max(1u,b); }
inline U phase(U dt, U period) {
    U d = dt % period;
    return std::min(d, period-d);
}

struct Node {
    U first=0, last=0, prev=0, count=0;
    U repo=NONE, author=NONE, recent=NONE, recent_repo=NONE;
    U rel_count[14]{}, rel_time[14]{};
    // Four event intensities, expressed at the most recent instant.
    float strength[4]{};
    void touch(U now, U rel, U neighbor) {
        if (!count) first=now;
        const float period[4]={60, 3600, 86400, 604800};
        for (U i=0;i<4;++i)
            strength[i] = 1 + strength[i]*std::exp(-float(now-last)/period[i]);
        rel_count[rel]++;
        rel_time[rel]=now;
        count++;
        prev=last;
        last=now;
        recent=neighbor;
    }
};

struct Cycles {
    U hours[24]{}, weekdays[7]{}, prev_time[16]{};
    U events = 0;
    U actors[4] = {NONE,NONE,NONE,NONE};
    U first_open=0, last_open=0, last_close=0;
    U resolved=0, rapid=0, no_author=0;
    void contributor(U author) {
        if (author==NONE) { ++no_author; return; }
        for (U& slot:actors) {
            std::swap(slot,author);
            if (author==actors[0] || author==NONE) break;
        }
    }
    void add(U t) {
        ++hours[t/3600%24];
        ++weekdays[t/86400%7];
        prev_time[events++%16]=t;
    }
};

struct Row {
    float values[121];
    int n=0;
    void add(float v) {
        check(n<121,"feature width");
        values[n++]=v;
    }
    void pair(const Pair& p, U now) {
        add(p.count);
        add(age(now,p.last));
    }
};

struct Graph {
    std::vector<uint8_t> type;
    std::vector<Node> nodes;
    Pairs pairs;
    std::vector<U> index;
    std::vector<Cycles> periodic;
    explicit Graph(std::vector<uint8_t> types, int bits=25):
        type(std::move(types)), nodes(type.size()), pairs(bits), index(type.size(),NONE) {
        U n=0;
        for (size_t i=0; i<type.size(); ++i) if (type[i]==1) index[i]=n++;
        periodic.resize(n);
    }
    // All updates below take place AFTER the last prediction at this timestamp.
    // Canonical order makes even the memory for later groups invariant to input ties.
    void update(const std::vector<Edge>& edges, U a, U b) {
        // First collect item-to-repository links and opening users.
        for (U k=a;k<b;++k) {
            auto [t,u,v,r]=edges[k];
            if (item(type[u]) && type[v]==1) nodes[u].repo=v;
            if (r==3 || r==7) nodes[v].author=u;
        }
        for (U k=a;k<b;++k) {
            auto [t,u,v,r]=edges[k];
            nodes[u].touch(t,r,v);
            nodes[v].touch(t,r,u);
            pairs.add(u,v,t);
            if (type[v]==1) {
                Cycles& c=periodic[index[v]];
                c.add(t);
                if (r==4 || r==0) {
                    if (!c.first_open) c.first_open=t;
                    c.last_open=t;
                    c.contributor(nodes[u].author);
                }
                if (r==6 || r==2) {
                    c.last_close=t;
                    ++c.resolved;
                    if (t-nodes[u].first<=3600) ++c.rapid;
                }
            }
            if (type[u]!=2) continue;
            U repo=type[v]==1 ? v : nodes[v].repo;
            if (repo!=NONE) {
                nodes[u].recent_repo=repo;
                pairs.add(u,repo,t,1);
                if (r==1 || r==5) pairs.add(u,repo,t,2);
            }
            U author=nodes[v].author;
            if (author!=NONE && author!=u) pairs.add(u,author,t,3);
        }
    }
    Row features(U t, U u, U v, U r) const {
        const Node &s=nodes[u], &d=nodes[v];
        Row x;
        x.add(r); x.add(type[u]); x.add(type[v]);
        x.add(s.count); x.add(age(t,s.last)); x.add(s.rel_count[r]);
        x.add(age(t,s.rel_time[r]));
        x.add(d.count); x.add(age(t,d.last)); x.add(age(t,d.first));
        x.add(d.rel_count[r]); x.add(age(t,d.rel_time[r]));
        x.add(ratio(d.rel_count[r],d.count));
        x.pair(pairs.lookup(u,v),t);
        x.add(s.recent==v); x.add(d.recent==u);
        x.add(s.repo==v); x.add(d.author==u);
        x.add(s.recent_repo==v);
        // 20 basic, then workload and relation mix.
        x.add(age(t,d.prev)); x.add(age(d.last,d.prev));
        for (float z:d.strength) x.add(z);
        x.add(ratio(d.count,1+t-d.first)*86400);
        x.add(ratio(d.rel_count[r],1+t-d.first)*86400);
        for (U j: {0u,2u,4u,6u,8u,9u,11u,13u}) {
            x.add(d.rel_count[j]); x.add(age(t,d.rel_time[j]));
        }
        x.add(int(d.rel_count[0])-int(d.rel_count[2]));
        x.add(int(d.rel_count[4])-int(d.rel_count[6]));
        U ty=type[v], op=OPEN[ty], cl=CLOSE[ty], re=REOPEN[ty];
        x.add(d.rel_time[op]>d.rel_time[cl]);
        x.add(d.rel_time[re]>d.rel_time[cl]);
        // 48. Context of an item as observed through earlier timestamps.
        const Node empty{};
        const Node &repo=d.repo==NONE ? empty : nodes[d.repo];
        const Node &author=d.author==NONE ? empty : nodes[d.author];
        x.add(d.repo!=NONE); x.add(d.author!=NONE);
        x.add(repo.count); x.add(age(t,repo.last));
        x.add(repo.rel_count[op]); x.add(age(t,repo.rel_time[cl]));
        x.add(author.count); x.add(age(t,author.last));
        x.add(s.recent_repo!=NONE && s.recent_repo==d.repo);
        x.add(d.repo!=NONE && repo.recent==v);
        x.add(d.author!=NONE && author.recent==v);
        x.add(d.author!=NONE && s.recent==d.author);
        const Pair none{};
        x.pair(d.repo==NONE ? none : pairs.lookup(u,d.repo,1),t);
        x.pair(d.repo==NONE ? none : pairs.lookup(u,d.repo,2),t);
        x.pair(d.author==NONE ? none : pairs.lookup(u,d.author,3),t);
        x.pair(d.author==NONE ? none : pairs.lookup(d.author,u,3),t);
        x.pair(d.repo==NONE || d.author==NONE ? none : pairs.lookup(d.author,d.repo,1),t);
        x.pair(type[u]!=2 || ty!=1 ? none : pairs.lookup(u,v,1),t);
        x.pair(s.author==NONE || ty!=1 ? none : pairs.lookup(s.author,v,1),t);
        // 74. Activity relative to the query clock.
        x.add(t%60); x.add(t%3600); x.add(t/3600%24); x.add(t/86400%7);
        x.add(phase(t-d.last,86400)*(d.last!=0));
        x.add(phase(t-d.rel_time[r],86400)*(d.rel_time[r]!=0));
        x.add(phase(t-d.last,3600)*(d.last!=0));
        if (ty==1) {
            const Cycles& q=periodic[index[v]];
            U h=t/3600%24, w=t/86400%7;
            x.add(q.hours[h]);
            x.add(ratio(q.hours[h],q.events));
            x.add(ratio(q.hours[h]+q.hours[(h+23)%24]+q.hours[(h+1)%24],q.events));
            x.add(ratio(q.weekdays[w],q.events));
            U daily=86400, hourly=3600, weekly=604800, minute=60;
            for (U i=0; i<std::min(q.events,16u); ++i) {
                U dt=t-q.prev_time[i];
                daily=std::min(daily,phase(dt,86400));
                hourly=std::min(hourly,phase(dt,3600));
                weekly=std::min(weekly,phase(dt,604800));
                minute=std::min(minute,phase(dt,60));
            }
            x.add(daily); x.add(hourly); x.add(weekly); x.add(minute);
        } else for (int i=0;i<8;++i) x.add(0);
        check(x.n==89,"feature layout");
        // 89. Repository contributors and lifecycle, strictly from prior events.
        if (ty==1) {
            const Cycles& c=periodic[index[v]];
            x.add(age(t,c.first_open)); x.add(age(t,c.last_open)); x.add(age(t,c.last_close));
            x.add(c.resolved); x.add(c.rapid); x.add(ratio(c.rapid,c.resolved)); x.add(c.no_author);
            U any=0, prior=0, newest=0, active=0, repeat=0;
            for (U a:c.actors) {
                if (a==NONE) break;
                const Node& actor=nodes[a];
                ++any;
                newest=std::max(newest,actor.last);
                prior=std::max(prior,actor.rel_time[r==0 ? 7 : 3]);
                active+=t-actor.last<3600;
                repeat+=actor.recent_repo==v;
            }
            x.add(any); x.add(age(t,newest)); x.add(age(t,prior)); x.add(active); x.add(repeat);
            U a=c.actors[0];
            const Node& lead=a==NONE ? empty : nodes[a];
            x.add(lead.count); x.add(age(t,lead.last)); x.add(lead.recent_repo==v);
            x.add(lead.rel_count[3]); x.add(lead.rel_count[7]);
            x.add(lead.strength[0]); x.add(lead.strength[1]); x.add(lead.strength[2]);
            x.pair(a==NONE ? none : pairs.lookup(a,v,1),t);
            x.add(ratio(d.rel_count[4],d.count)); x.add(ratio(d.rel_count[0],d.count));
            x.add(ratio(d.rel_count[6],d.rel_count[4]));
            x.add(ratio(d.rel_count[2],d.rel_count[0]));
            x.add(ratio(d.rel_count[r],1+t-d.first));
            x.add(ratio(d.rel_count[r],1+t-d.rel_time[r]));
            x.add(ratio(d.count,1+t-d.last));
            x.add(t%86400); x.add(phase(t,3600)); x.add(phase(t,60));
        } else for (int i=0;i<32;++i) x.add(0);
        check(x.n==121,"extended feature layout");
        return x;
    }
};
