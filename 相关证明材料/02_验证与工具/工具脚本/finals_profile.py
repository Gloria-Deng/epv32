"""Count each execution cycle once, using the unmodified board RTL and resident firmware."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from finals_check import ROOT, bench, image_batches
sys.path.insert(0, str(bench / 'night_road_next10/day14_resident_weight_buffer'))
sys.path.insert(0, str(ROOT / '02_验证与工具/流程脚本'))
import run_resident_sim as sim


OBSERVE = """
        auto* cpu = board_.rootp;
        #define EX(x) cpu->epv32_pynq_top__DOT__u_core__DOT__##x
        trace << unsigned(EX(idex_valid)) << ',' << unsigned(EX(ex_commit)) << ','
              << EX(idex_pc) << ',' << EX(idex_inst) << ',' << EX(fwd1) << ','
              << EX(fwd2) << ',' << EX(alu_y) << ',' << EX(u_rf__DOT__rf)[2] << '\\n';
        #undef EX
"""

def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def compile_model(folder, source, enabled, example):
    original = sim.HERE
    folder.mkdir(parents=True, exist_ok=True)
    code = (original / 'simulate_resident.cpp').read_text(encoding="utf-8")
    code = code.replace('    void tick() {', '    std::ofstream trace{"exec.csv"};\n    void tick() {')
    code = code.replace('board_.clk = 1;', OBSERVE + '        board_.clk = 1;')
    (folder / "simulate_resident.cpp").write_text(code, encoding="utf-8")
    shutil.copyfile(original / "layout_verification.json", folder / "layout_verification.json")
    (folder / 'cases.txt').write_text('', encoding='ascii')
    sim.HERE, sim.SOURCE, sim.WORK = folder, source, folder
    sim.RTL = ROOT / '01_设计源码/处理器RTL'
    try:
        sim.run('rtl', enabled, [example])
    finally:
        sim.HERE = original
    return folder / '01_设计源码/处理器RTL/obj/Vepv32_pynq_top.exe'


def prepare_cases(work, data, indices):
    images, _ = next(image_batches(data, max(indices) + 1, 8))
    cases = []
    for i in indices:
        path = work / f'img{i:02}.mem'
        pixels = images[i].tobytes().ljust(512, b'\0')
        path.write_text(''.join(f'{int.from_bytes(pixels[j:j+4], "little"):08x}\n'
                                for j in range(0,512,4)), encoding='ascii')
        cases.append(dict(name=f'img{i:02}', mode=31, adaptive=True, input=str(path)))
    return cases


def run_model(executable, folder, source, cases):
    folder.mkdir(exist_ok=True)
    image = (source / 'resident.bin').read_bytes().ljust(48*1024, b'\0')
    for name, start, end in (('lo', 0, 32768), ('hi', 32768, 49152)):
        (folder / f'firmware_{name}.mem').write_text(''.join(
            f'{int.from_bytes(image[i:i+4], "little"):08x}\n' for i in range(start, end, 4)), encoding="ascii")
    results = []
    for case in cases:
        args = [executable, case['name'], '31', '1', case['input']]
        p = subprocess.run(args, cwd=folder, text=True, capture_output=True, check=True)
        (folder / 'exec.csv').replace(folder / (case['name'] + '.csv'))
        (folder / (case['name'] + '.txt')).write_text(p.stdout+p.stderr, encoding='ascii')
        results.append(p.stdout.strip())
    print(folder.name, results[0], flush=True)


def simulate(args):
    os.environ.update(sim.tc_env.build_subprocess_env({
        "VERILATOR_ROOT": sim.tc_env.find_verilator_root(sim.VERILATOR)
        or str(sim.VERILATOR.parent.parent/'share/verilator')}, include_verilator=True))
    work = args.build / 'profiles'
    work.mkdir(exist_ok=True)
    cases = prepare_cases(work, args.data, [1, 0, 8, 17])
    compiled = {}
    for name in args.names:
        source = args.build / name / 'shared'
        layout = json.loads((source / 'resident_weight_layout.json').read_text())['images']
        ranges = tuple(layout[key]['address'] for key in ('image8','image10'))
        for enabled in ([True,False] if name in ('row', '4x2', '4x4') else [True]):
            key = ranges if enabled else ()
            if key not in compiled:
                directory = work / ('rtl_' + '_'.join(hex(x) for x in key))
                compiled[key] = compile_model(directory, source, enabled, cases[0])
            run_model(compiled[key], work / (name if enabled else name+'_off'), source, cases)


def symbols(elf, nm):
    listing = subprocess.check_output([nm, "-S", "-n", elf], encoding="ascii")


    result = {}
    for line in listing.splitlines():
        items = line.split()
        if len(items) == 3 and items[-1] == "__stack_top":
            result["top"] = int(items[0], 16)
        if len(items) != 4:
            continue
        addr, size, _, name = items
        if name.startswith('epv32_image8_cifar10_int8_w_conv'):
            result[int(name[-1])] = (int(addr,16), int(size,16))
        if (name, int(size,16)) in (('l1a', 592), ('l2a', 272)):
            result[name] = int(addr,16)
    return result


def category(inst, address, weight, stack):
    opcode, f3 = inst & 127, (inst >> 12) & 7
    if opcode == 11:
        if f3 == 0:
            return "weights" if weight[0] <= address < sum(weight) else "other_lvb"
        return {1:"svb",2:"broadcast",3:"extract",4:"config"}.get(f3, "custom0")
    if opcode == 43:
        return {2:"mac",13:"mac",4:"requant",14:"requant_relu",5:"copy_max",6:"relu"}.get(inst>>25, "vector")
    if opcode in (3,35):
        return ("stack_" if address >= stack else "data_") + ("load" if opcode == 3 else "store")
    if opcode in (99,103,111):
        return "control"
    if opcode == 115:
        return "csr"
    return "scalar_alu"


def measure_layer(segment, symbols, number):
    output = {}
    counts = Counter()
    retired = Counter()
    lo = symbols[f'l{number}a']
    end = lo + (576 if number==1 else 256)
    sp = min(row[-1] for row in segment)
    active = None
    loads = []
    for valid, done, pc, inst, a, b, y, _ in segment:
        if not valid:
            counts['empty'] += 1
            continue


        if active is None:
            active = category(inst, a if (inst & 127)==11 else y, symbols[number], sp)
            if active == "weights":
                loads.append([pc, a, 0])
        if active == "weights":
            loads[-1][-1] += 1
        counts[active] += 1
        if done:
            retired[active] += 1
            if (inst & 127) == 35 and lo <= y < end:
                output[y] = b
            active = None
    if sorted(output) != list(range(lo, end, 4)):
        raise RuntimeError(f'conv{number} output stores incomplete')
    return counts, retired, tuple(output[addr] for addr in sorted(output)), loads


def analyse(args):
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    summary, details, observed, accesses = [], [], {}, []
    for name in args.names:
        src = args.build / name / 'shared'
        sym = symbols(src/'resident.elf', args.nm)
        for variant in ([name,name+'_off'] if name in ('row','4x2','4x4') else [name]):
            for case in ('img01','img00','img08','img17'):
                base = args.build / 'profiles' / variant / case
                with base.with_suffix('.csv').open() as stream:
                    trace = [tuple(map(int, row)) for row in csv.reader(stream)]
                raw = base.with_suffix('.txt').read_text().splitlines()[0].split(',')
                l1,l2,fc = map(int,raw[1:4])
                passes,total = int(raw[14]) & 255, int(raw[16])
                marks = [i for i, (_,done,_,ins,*_) in enumerate(trace)
                         if done and ins & 0xfff0007f == 0xb0000073]
                if len(marks) != 2+4*passes or marks[-1]-marks[0] != total:
                    raise ValueError(f'whole image timer mismatch: {variant} {case}')
                observed_data = [tuple(raw[4:15]), tuple(raw[17:])]
                stack = sym["top"] - min(row[-1] for row in trace if 0x80000000 < row[-1] <= sym['top'])
                entry = dict(build=variant, case=case, passes=passes, l1=l1, l2=l2, pool_fc=fc,
                             total=total, external=total-passes*(l1+l2+fc), stack_peak=stack,
                             binary_bytes=(src/'resident.bin').stat().st_size)
                for turn in range(passes):
                    for number, elapsed in [(1,l1),(2,l2)]:
                        a = 1 + turn * 4 + number - 1
                        segment = trace[marks[a]:marks[a+1]]
                        cycles, done, values, loads = measure_layer(segment, sym, number)
                        observed_data.append(values)
                        if sum(cycles.values()) != elapsed:
                            raise ValueError(f'layer timer mismatch: {variant} {case}')
                        if turn == 0:
                            entry[f'l{number}_weight_loads'] = done['weights']
                            entry[f'l{number}_weight_cycles'] = cycles['weights']
                            entry[f'l{number}_addresses'] = len({addr for _,addr,_ in loads})
                            entry[f'l{number}_two_cycles'] = sum(n == 2 for _,_,n in loads)
                            if case == "img01":
                                for i,(pc,addr,n) in enumerate(loads):
                                    accesses.append(dict(build=variant,layer=number,order=i,
                                                         pc=hex(pc),address=hex(addr),cycles=n))
                        for op,n in sorted(cycles.items()):
                            details.append(dict(build=variant, case=case, inference=turn+1, layer=number,
                                                activity=op, cycles=n, instructions=done[op],
                                                other_cycles=n-done[op]))
                if observed.setdefault(case, observed_data) != observed_data:
                    raise ValueError(f'{variant} differs in activations, scores or passes for {case}')
                summary.append(entry)
                if case=='img01':
                    print(variant, total, l1, l2, stack, entry['l1_weight_loads'], entry['l2_weight_loads'])
    write_csv(dest/'loads01.csv', accesses)
    write_csv(dest/'profile.csv', summary)
    write_csv(dest/'cycle_details.csv', details)
    print(len(summary), 'image cases: all convolution outputs, first/final scores and passes match')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument('names', nargs='*', default=['row','4x2','4x4','fixed','3x3','6x3','3x6','6x2','2x6'])
    parser.add_argument('--analyse-only', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'03_实验与结果/results/finals/conv1')
    parser.add_argument('--nm', default=sim.tc_env.find_tool('riscv64-unknown-elf-nm') or 'riscv64-unknown-elf-nm')
    args = parser.parse_args()
    args.build = args.build.resolve()
    if not args.analyse_only:
        simulate(args)
    analyse(args)


if __name__ == '__main__':
    main()
