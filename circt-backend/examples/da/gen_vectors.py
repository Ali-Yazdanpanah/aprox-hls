import re,sys,random,numpy as np
src=open(sys.argv[1]).read(); out=sys.argv[2]
K,N=26,5
nums=[int(x) for x in re.findall(r'-?\d+', src[src.index('dense<['):src.index(']> : tensor<26x5xi8>')])]
W=np.array(nums).reshape(K,N).astype(np.int64)
random.seed(9); rows=[[-128]*K,[127]*K,[0]*K,[(-128 if i%2 else 127) for i in range(K)],[-1]*K,[1]+[0]*(K-1)]
rows+=[[random.randint(-128,127) for _ in range(K)] for _ in range(300)]
X=np.array(rows,dtype=np.int64); Y=X@W
open(out+'/act.hex','w').write("\n".join("%02x"%(v&255) for r in rows for v in r)+"\n")
open(out+'/exp.hex','w').write("\n".join("".join("%08x"%(int(Y[i,j])&0xffffffff) for j in reversed(range(N))) for i in range(len(rows)))+"\n")
print(len(rows),"rows; |y|max",abs(Y).max())
