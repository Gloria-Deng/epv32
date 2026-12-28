from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'review_with_second'/'regions'; OUT.mkdir(exist_ok=True)
font=ImageFont.load_default(size=18)
regions={
'day15_N08003_0000':(340,290,960,700),
'day15_N08003_2000':(340,290,960,700),
'day15_N08019_0000':(650,420,1020,600),
'day15_N08019_1000':(540,430,860,600),
'day15_N09001_2000':(40,450,1020,640),
'day15_N02054_1000':(500,480,1000,720),
'day15_N02054_3000':(620,460,900,660),
}
for image_id,box in regions.items():
    im=Image.open(ROOT/'raw_frames'/f'{image_id}.jpg').convert('RGB').crop(box)
    arr=np.asarray(im).astype(np.float32)/255
    enh=Image.fromarray(np.uint8(np.clip(arr**0.45*255,0,255)))
    sheet=Image.new('RGB',(im.width*2,im.height+40),(10,10,10)); d=ImageDraw.Draw(sheet)
    for j,(pic,label) in enumerate([(im,'raw'),(enh,'gamma0.45')]):
        sheet.paste(pic,(j*im.width,40)); d.text((j*im.width+10,10),f'{image_id} {label}',fill='white',font=font)
    sheet.save(OUT/f'{image_id}_region.jpg',quality=96)
print('done')
