"""Download the four alternating elements of the AMI table microphone array."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.request import Request, urlopen
import wave

CHANNELS = (1,3,5,7)
SERVER = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
CHUNK = 8 * 1024**2


def filename(meeting, channel):
    return f"{meeting}.Array1-{channel:02d}.wav"


def existing(name, places):
    for folder in places:
        path=folder/name
        if path.is_file():
            return path
    return None


def fetch(task):
    meeting,channel,output,existing_roots=task
    name=filename(meeting,channel)
    destination=output/name
    prior=existing(name,[output,*existing_roots])
    if prior:
        print(name, str(prior),flush=True)
        return prior
    temporary=destination.with_suffix(".part")
    url=f"{SERVER}/{meeting}/audio/{name}"
    start=0
    total=None
    with temporary.open("wb") as target:
        while total is None or start<total:
            stop=start+CHUNK-1 if total is None else min(total-1,start+CHUNK-1)
            for retry in range(5):
                target.seek(start)
                target.truncate()
                try:
                    request=Request(url,headers={"Range":f"bytes={start}-{stop}","User-Agent":"curl/8.16.0"})
                    with urlopen(request,timeout=45) as response:
                        portion=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
                        if portion and (int(portion[1])!=start or int(portion[2])>stop):
                            raise OSError("Unexpected byte range")
                        if start and not portion:
                            raise OSError("Expected a partial WAV response")
                        copyfileobj(response,target,256*1024)
                        if portion and target.tell()!=int(portion[2])+1:
                            raise OSError("Unfinished partial WAV")
                        total=int(portion[3]) if portion else int(response.headers["Content-Length"])
                        start=target.tell()
                        break
                except (OSError,ValueError) as error:
                    print(name,"offset",start,"retry",retry+1,error,flush=True)
                    if retry==4:
                        raise
    with wave.open(str(temporary),"rb") as wav:
        if temporary.stat().st_size < wav.getnframes()*wav.getnchannels()*wav.getsampwidth()+44:
            raise OSError(f"{name}: incomplete WAV")
    temporary.replace(destination)
    print(name, destination.stat().st_size,flush=True)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development","test"),required=True)
    parser.add_argument("--groups",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--existing",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    groups=json.loads(args.groups.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(fetch,[(m,ch,args.out,args.existing) for m in groups[args.split] for ch in CHANNELS]))
    (args.out/(args.split+"_paths.json")).write_text(
        json.dumps({p.name:str(p.resolve()) for p in data},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

