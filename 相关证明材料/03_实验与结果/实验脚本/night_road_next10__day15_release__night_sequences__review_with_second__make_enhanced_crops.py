from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review_with_second' / 'enhanced_crops'
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((ROOT / 'annotations_candidate.csv').open(encoding='utf-8-sig')))
by_image = {}
for r in rows:
    if r['official_sequence_id'] in {'N09001','N02054','N02044'}:
        by_image.setdefault(r['image_id'], []).append(r)
font = ImageFont.load_default(size=18)
for image_id, items in by_image.items():
    im = Image.open(ROOT / 'raw_frames' / f'{image_id}.jpg').convert('RGB')
    sheet = Image.new('RGB', (1200, len(items)*250), (10,10,10))
    d = ImageDraw.Draw(sheet)
    for i,r in enumerate(items):
        x1,y1,x2,y2 = map(int,(r['x1'],r['y1'],r['x2'],r['y2']))
        pad=40
        box=(max(0,x1-pad),max(0,y1-pad),min(1280,x2+pad),min(720,y2+pad))
        crop=im.crop(box)
        arr=np.asarray(crop).astype(np.float32)/255.0
        enhanced=Image.fromarray(np.uint8(np.clip(arr**0.45*255,0,255)))
        for j,(pic,label) in enumerate([(crop,'raw'),(enhanced,'gamma0.45')]):
            pic=pic.resize((580,220))
            px=j*600+10; py=i*250+25
            sheet.paste(pic,(px,py))
            d.text((px,py-20),f"{r['annotation_id']} {r['evaluation_class']} {label}",fill='white',font=font)
            cx,cy=box[0],box[1]
            sx=580/(box[2]-box[0]); sy=220/(box[3]-box[1])
            d.rectangle((px+(x1-cx)*sx,py+(y1-cy)*sy,px+(x2-cx)*sx,py+(y2-cy)*sy),outline=(255,210,0),width=2)
    sheet.save(OUT/f'{image_id}_raw_vs_enhanced.jpg',quality=95)
print('done')
