"""Bake reference-frame appearance maps for the offline viewer; no changes to mesh data."""
from pathlib import Path
import base64,json,cv2,numpy as np
root=Path(__file__).resolve().parents[1];web=root/'web';out=root/'output'/'texture_preview';out.mkdir(exist_ok=True)
def bake(name,box):
    video=web/'videos'/name;cap=cv2.VideoCapture(str(video));ok,frame=cap.read();cap.release();assert ok,name
    x,y,r,b=map(round,box);h,w=frame.shape[:2];roi=frame[max(0,y):min(b,h),max(0,x):min(r,w)]
    roi=cv2.copyMakeBorder(roi,max(-y,0),max(0,b-h),max(0,-x),max(0,r-w),cv2.BORDER_REPLICATE)
    # Keep tissue-scale shading as well as local contrast; suppress codec grain and bright halos.
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY).astype(np.float32)
    fine=cv2.GaussianBlur(gray,(0,0),.65)
    mid=cv2.GaussianBlur(gray,(0,0),3.2)
    broad=cv2.GaussianBlur(gray,(0,0),14)
    def band(x):
        return np.tanh(x/max(1.,np.percentile(np.abs(x),90)))
    tex=np.clip(185+42*band(fine-mid)+33*band(mid-broad)+18*band(broad-np.median(broad)),82,250).astype('uint8')
    assert tex.std()>5;print(name,box,tex.shape,round(tex.std(),1));cv2.imwrite(str(out/(video.stem+'.png')),tex)
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',tex)[1]).decode()
maps={'ipsc':bake('cycle.mp4',(130,107,378,393)),'adult':{}}
for tag,box in {'CTR':(-234,-104,268,97),'ISO':(-236,-67,301,69),'VERA':(-293,-64,309,67)}.items():
    f=np.load(root/'output'/'adult'/f'contours_{tag}.npz');pk=f['peaks'];k=np.argmin(abs(pk-int(f['T'])//2));a,b=pk[k:k+2];cx,cy=[float(f[key][a:b].mean()) for key in ('cx','cy')];maps['adult'][tag]=bake(f'adult_{tag}_cycle.mp4',np.rint(np.array(box)+[cx,cy,cx,cy]).astype(int).tolist())
(web/'cell-textures.js').write_text('window.cellTextures='+json.dumps(maps,separators=(',',':'))+';\n',encoding='utf8')
