# rows with stations the sample cannot see, on both sides of chunk edges, 100-byte names, min/max values
import random,sys
random.seed(5); n=5_000_000; names=["S%d"%i for i in range(700)]
late=["Zoë "+"é"*48, "x"*100, "a", "ab;"[:2]+"c"*6, "12345678","1234567","1234567890123456","123456789012345"]
stats={}
with open(sys.argv[1],'w',encoding='utf-8') as f:
    out=[]
    for i in range(n):
        s = random.choice(late) if random.random()<8e-6 else names[int(random.random()*700)]
        t=random.randint(-999,999); e=stats.get(s)
        if e is None: stats[s]=[t,t,t,1]
        else:
            if t<e[0]: e[0]=t
            if t>e[1]: e[1]=t
            e[2]+=t; e[3]+=1
        out.append("%s;%s%d.%d\n"%(s,'-' if t<0 else '',abs(t)//10,abs(t)%10))
    f.write(''.join(out))
def d(t): return "%s%d.%d"%('-' if t<0 else '',abs(t)//10,abs(t)%10)
with open(sys.argv[2],'w',encoding='utf-8') as f:
    f.write("{"+", ".join("%s=%s/%s/%s"%(k,d(v[0]),d((2*v[2]+v[3])//(2*v[3])),d(v[1])) for k,v in sorted(stats.items(), key=lambda kv: kv[0].encode('utf-16-be')))+"}\n")
