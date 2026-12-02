L=42; H=2048; I=6144; V=130560; HQ=16; HKV=2; D=128; CTX=4600
BW=1513e9
W=(L*(H*H+H*H+H*HKV*D*2+3*H*I)+V*H)*2
print("W = %.2f GB" % (W/1e9))
for b in (32,64,128,192,224):
    kv=b*CTX*L*2*HKV*D*2
    tot=W+kv
    ideal=tot/BW
    for util in (0.241,0.35,0.50):
        print("  b=%3d  kv=%5.2f GB  tot=%5.2f GB ideal=%5.1fms  util=%4.1f%% -> %6.0f tok/s" % (b,kv/1e9,tot/1e9,ideal*1e3,util*100,b/(ideal/util)))
    print()
