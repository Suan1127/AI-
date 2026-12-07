import sys,time,os,hashlib
import numpy as np, cv2
import tflite_runtime, tflite_runtime.interpreter as tfl
print(sys.version.split()[0], "np",np.__version__,"cv",cv2.__version__,"tfl",tflite_runtime.__version__)
gui=[l.strip() for l in cv2.getBuildInformation().splitlines() if "GUI" in l or "GTK" in l or "QT" in l]
print("GUI:",gui)
d=os.path.expanduser("~/camera_test/")
cap=cv2.VideoCapture(0)
cap.set(3,320);cap.set(4,240);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
frame=None
for i in range(15):
    ok,f=cap.read()
    if ok: frame=f
print("camera", cap.isOpened(), None if frame is None else (frame.shape, float(frame.mean())))
cap.release()
if frame is None: frame=np.random.randint(0,255,(240,320,3),np.uint8)
for n in ["RPS_PreTrained_DenseNet","RPS_PreTrained_DenseNet_Pruning","RPS_PreTrained_DenseNet_Pruned_Quant"]:
    p=d+n+".tflite"
    print("==",n,os.path.getsize(p),hashlib.md5(open(p,"rb").read()).hexdigest())
    for th in (1,4):
        try:
            it=tfl.Interpreter(model_path=p,num_threads=th); it.allocate_tensors()
            i=it.get_input_details()[0]; o=it.get_output_details()[0]
            if th==1: print(" in",i["shape"],i["dtype"].__name__,i["quantization"]," out",o["shape"],o["dtype"].__name__,o["quantization"])
            h,w=i["shape"][1:3]
            for lab,src in (("BGR",frame),("RGB",cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))):
                x=cv2.resize(src,(int(w),int(h)))[None].astype(i["dtype"])
                it.set_tensor(i["index"],x); it.invoke()
                if th==1: print(" ",lab,it.get_tensor(o["index"])[0])
            t=[]
            for _ in range(60):
                a=time.perf_counter(); it.set_tensor(i["index"],x); it.invoke(); it.get_tensor(o["index"]); t.append((time.perf_counter()-a)*1e3)
            t=t[10:]; print("  threads",th,"mean %.2f ms p95 %.2f"%(np.mean(t),np.percentile(t,95)))
        except Exception as e: print("  FAIL",th,type(e).__name__,str(e)[:500])