import tempfile
import sys,subprocess,os,figs
EDGE=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
here=os.path.dirname(os.path.abspath(__file__))
for src,lang,out in [a.split(':') for a in sys.argv[1:]]:
    h=figs.fill(open(os.path.join(here,src),encoding='utf-8').read(),lang,open(os.path.join(here,'paper.html'),encoding='utf-8').read())
    assert '%%' not in h
    b=os.path.join(here,'_'+src); open(b,'w',encoding='utf-8').write(h)
    r=subprocess.run([EDGE,'--headless','--disable-gpu','--no-pdf-header-footer','--print-to-pdf='+os.path.join(here,out),'file:///'+b.replace('\\','/')],capture_output=True,text=True)
    import fitz
    from PIL import Image
    d=fitz.open(os.path.join(here,out));print(out,len(d),'pages')
    ims=[]
    for p in d:
        px=p.get_pixmap(dpi=60);ims.append(Image.frombytes('RGB',(px.width,px.height),px.samples))
    w,hh=ims[0].size
    for k in range(0,len(ims),4):
        sh=Image.new('RGB',(w*4,hh),'white')
        for j,im in enumerate(ims[k:k+4]): sh.paste(im,(j*w,0))
        sh.save(os.path.join(tempfile.gettempdir(),'%s_%d.png'%(lang+src[:8],k//4)))
