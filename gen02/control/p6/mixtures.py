"""P6.1 exact continuous bounds and checked whole-document simulation witnesses."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import blake2b, sha256
from pathlib import Path
import csv
import gzip
import io
import json
import math
import sqlite3

from catalog import CONTROL, LAB, ROOT, load, plan, wp0, require_digest

BUDGETS = (400_000_000,500_000_000,750_000_000,1_000_000_000,1_500_000_000,2_234_000_000)
HYPOTHESIS = {"encyclopedia":35,"education":25,"prose":20,"science":10,"mathematics":7,"government":3}
FAMILY_CAP=Q(3,5)
AUTHOR_CAP=Q(3,100)
TAIL=4096
LANGS=("en","es")
CAPS = {"B": dict(wp0.DOMAINS),
        "C": dict(wp0.DOMAINS,encyclopedia=Q(35,100)),
        "D": dict(wp0.DOMAINS,encyclopedia=Q(45,100))}
SALT=b"P6.1/witness/20261205"


@dataclass(slots=True)
class Arc:
    to: tuple
    rev: int
    capacity: int
    cost: int
    original: int


class Flow:
    def __init__(self):
        self.edges=defaultdict(list)

    def put(self,a,b,cap,cost):
        if cap<0:
            raise ValueError("negative capacity")
        x=Arc(b,len(self.edges[b]),cap,cost,cap)
        y=Arc(a,len(self.edges[a]),0,-cost,0)
        self.edges[a].append(x)
        self.edges[b].append(y)
        return x

    def solve(self,source,sink,wanted):
        sent=0
        while sent<wanted:
            distance={source:0}
            parent={}
            queue=deque([source])
            pending={source}
            while queue:
                vertex=queue.popleft()
                pending.remove(vertex)
                for arc in self.edges[vertex]:
                    if arc.capacity and distance[vertex]+arc.cost < distance.get(arc.to,10**12):
                        distance[arc.to]=distance[vertex]+arc.cost
                        parent[arc.to]=vertex,arc
                        if arc.to not in pending:
                            queue.append(arc.to)
                            pending.add(arc.to)
            if sink not in parent:
                break
            step=wanted-sent
            cursor=sink
            while cursor!=source:
                cursor,arc=parent[cursor]
                step=min(step,arc.capacity)
            cursor=sink
            while cursor!=source:
                prev,arc=parent[cursor]
                arc.capacity-=step
                self.edges[cursor][arc.rev].capacity+=step
                cursor=prev
            sent+=step
        return sent


def cell_flow(cells,wanted,caps,rule="B",quality=None,add_supply=False,margin=0,empirical_limits=None):
    """Cell-level integer transport; excludes document discreteness and author caps."""
    graph=Flow()
    source=("source",)
    sink=("sink",)
    quality=quality or {}
    empirical_limits=empirical_limits or {}
    families=sorted({f for _,f in cells})
    cell_arcs=defaultdict(list)
    expansion={}
    for domain,cap in sorted(caps.items()):
        node=("domain",domain)
        allowed=max(0,math.floor(cap*(wanted-margin)))
        preferred=min(allowed,(HYPOTHESIS[domain]*wanted)//100) if rule=="D" else 0
        graph.put(source,node,preferred,-100)
        graph.put(source,node,allowed-preferred,0)
        if add_supply:
            newcomer=("new",domain)
            expansion[domain]=graph.put(node,newcomer,wanted,100000)
            graph.put(newcomer,sink,math.floor(FAMILY_CAP*wanted),0)
    for family in families:
        graph.put(("family",family),sink,math.floor(FAMILY_CAP*(wanted-margin)),0)
    for (domain,family),available in sorted(cells.items()):
        # Costs prefer a first exposure over additional copies at the same priority.
        base_cost=0
        if rule=="C":
            base_cost=25 if family=="Wikipedia" else 0
        if rule=="D":
            preference=quality.get((domain,family),0.0)
            base_cost=round(-28*preference)
            if family=="Wikipedia":
                base_cost+=10
            if domain in {"education","science","mathematics"}:
                base_cost-=8
        capacity=empirical_limits.get((domain,family),4*available)
        for exposure in range(4):
            allowed=max(0,min(available,capacity-exposure*available))
            cell_arcs[domain,family].append(graph.put(("domain",domain),("family",family),allowed,
                                                      base_cost+6*exposure))
    sent=graph.solve(source,sink,wanted)
    assignment={cell:sum(arc.original-arc.capacity for arc in arcs) for cell,arcs in cell_arcs.items()}
    acquisitions={k:arc.original-arc.capacity for k,arc in expansion.items() if arc.original-arc.capacity}
    return sent,assignment,acquisitions


@dataclass(slots=True)
class Doc:
    id:str
    language:str
    domain:str
    family:str
    source:str
    author:str
    group:str
    inputs:int
    content:int
    targets:int
    rank:bytes


def load_groups(db):
    buckets=defaultdict(list)
    docs={}
    for row in db.execute("SELECT id,language,domain,family,source,author_key,group_id,inputs,content,targets FROM docs"):
        d=Doc(*row,blake2b(row[0].encode(),key=SALT,digest_size=10).digest())
        buckets[d.language,d.domain,d.family].append(d)
        docs[d.id]=d
    # Alternate works within cells before taking a second fragment from one work.
    for key,values in buckets.items():
        grouped=defaultdict(list)
        for d in sorted(values,key=lambda d:d.rank):
            grouped[d.group].append(d)
        rounds=[[] for _ in range(max(map(len,grouped.values())))]
        for members in grouped.values():
            for slot,d in zip(rounds,members):
                slot.append(d)
        buckets[key]=[d for slot in rounds for d in slot]
    return buckets,docs


def trim_table(chosen,cap):
    """Small exact-sum removal options for balancing whole-document allocations."""
    paths={0:None}
    by_length=Counter()
    for d,exposures in sorted(chosen.values(),key=lambda pair:(pair[0].inputs,pair[0].rank)):
        size=d.inputs
        if size>cap:
            break
        if by_length[size]>=8:
            continue
        by_length[size]+=1
        for value in tuple(paths):
            after=value+size
            if after<=cap and after not in paths:
                paths[after]=(value,d.id)
        if len(paths)==cap+1:
            break
    return paths


def one_document_trims(chosen,cap):
    depths={0:None}
    for d,_ in chosen.values():
        if d.inputs<=cap and (d.inputs not in depths or d.rank<chosen[depths[d.inputs][1]][0].rank):
            depths[d.inputs]=(0,d.id)
    return depths


def align(chosen):
    totals={lang:sum(d.inputs*n for d,n in rows.values()) for lang,rows in chosen.items()}
    if totals["en"]==totals["es"]:
        return
    gap=abs(totals["en"]-totals["es"])
    cap=max(8192,gap+2048)
    if cap>100000:
        raise ValueError("allocation already too far from exact balance")
    for trims in (one_document_trims,trim_table):
        ta,tb=(trims(chosen[lang],cap) for lang in LANGS)
        possible=(totals["en"]-x for x in ta if totals["es"]-(totals["en"]-x) in tb)
        exact=max(possible,default=-1)
        if exact>=0:
            break
    else:
        raise ValueError("could not align EN/ES without splitting whole documents")
    for lang,paths in zip(LANGS,(ta,tb)):
        at=totals[lang]-exact
        while at:
            at,identity=paths[at]
            d,n=chosen[lang][identity]
            if n==1:
                del chosen[lang][identity]
            else:
                chosen[lang][identity]=d,n-1


def allocate(buckets,quotas,half):
    selected={}
    for lang in LANGS:
        used=Counter()
        selected[lang]={}
        for cell,wanted in sorted(quotas[lang].items()):
            if not wanted:
                continue
            remaining=wanted
            for exposure in range(1,5):
                for d in buckets[(lang,*cell)]:
                    prev=selected[lang].get(d.id)
                    if (prev[1] if prev else 0)!=exposure-1 or d.inputs>remaining:
                        continue
                    if d.author and used[d.author]+d.inputs>math.floor(AUTHOR_CAP*(half-TAIL)):
                        continue
                    selected[lang][d.id]=d,exposure
                    remaining-=d.inputs
                    if d.author:
                        used[d.author]+=d.inputs
                    if not remaining:
                        break
                if not remaining:
                    break
    return selected


def describe(selected,caps=None):
    summary={}
    identity=sha256()
    for lang in LANGS:
        dimensions={key:Counter() for key in ("domain","source","family","author","group")}
        n_docs=Counter()
        cells=Counter()
        count=Counter()
        for identity_key,(d,exposures) in sorted(selected[lang].items()):
            assert 0<exposures<=4
            identity.update(f"{lang}\t{identity_key}\t{exposures}\n".encode())
            for unit in ("inputs","content","targets"):
                count[unit+"_unique"]+=getattr(d,unit)
                count[unit+"_processed"]+=getattr(d,unit)*exposures
            for measure in dimensions:
                value=getattr(d,measure)
                if value:
                    dimensions[measure][value]+=d.inputs*exposures
            n_docs[exposures]+=1
            cells[d.domain+"|"+d.family]+=d.inputs*exposures
        whole=count["inputs_processed"]
        if not whole:
            raise ValueError("empty mix")
        auth_peak=max(dimensions["author"].values(),default=0)
        if caps:
            for name, actual, allowed in (
                *((d,v,caps[d]*whole) for d,v in dimensions["domain"].items()),
                *((f,v,FAMILY_CAP*whole) for f,v in dimensions["family"].items()),
                ("author",auth_peak,AUTHOR_CAP*whole),
            ):
                if actual>allowed:
                    raise ValueError(f"{lang} {name} exceeds cap by {float(actual-allowed):.1f} input tokens")
        summary[lang]={
            "counts":dict(count),"docs":len(selected[lang]),
            "works":len(dimensions["group"]), "named_authors":len(dimensions["author"]),
            "named_author_input":sum(dimensions["author"].values()),
            "average_exposures_doc":sum(k*v for k,v in n_docs.items())/len(selected[lang]),
            "average_exposures_input":whole/count["inputs_unique"],
            "max_exposures":max(n_docs), "exposure_histogram":dict(n_docs),
            "domain":dict(dimensions["domain"]),"family":dict(dimensions["family"]),
            "source":dict(dimensions["source"]),"cell":dict(cells),"top_author":dimensions["author"].most_common(5),
            "top_work":dimensions["group"].most_common(5),"largest_author_share":auth_peak/whole,
            "max_family_share":max(dimensions["family"].values())/whole,
        }
    if caps:
        assert summary["en"]["counts"]["inputs_processed"]==summary["es"]["counts"]["inputs_processed"]
    sums=Counter()
    for item in summary.values():
        sums.update(item["counts"])
    for unit in ("inputs","content","targets"):
        sums[unit+"_repeated"]=sums[unit+"_processed"]-sums[unit+"_unique"]
    total_docs=sum(summary[k]["docs"] for k in LANGS)
    exposures=sum(sum(v*key for key,v in summary[k]["exposure_histogram"].items()) for k in LANGS)
    return {"overall":dict(sums),"languages":summary,"document_exposure_mean":exposures/total_docs,
            "input_exposure_mean":sums["inputs_processed"]/sums["inputs_unique"],
            "max_exposures":max(v["max_exposures"] for v in summary.values()),
            "witness_sha256":identity.hexdigest()}


def historical_A(by_id):
    archived=load(CONTROL/"records/plan.json")
    path=CONTROL/"records/plan-rows.tsv"
    require_digest(path, "af89426dfd25bcd3eb27e6086760f8258c6237b0dc6d0509341138ef7e775c75")
    with path.open("rb") as stream:
        stream.readline()
        digest=sha256()
        for line in stream:
            digest.update(line)
    if digest.hexdigest()!=archived["plan_rows_sha256"]:
        raise ValueError("historical plan rows differ from the certified data-row digest")
    selection={lang:{} for lang in LANGS}
    absent=Counter()
    with path.open(encoding="utf-8",newline="") as stream:
        records=csv.DictReader(stream,delimiter="\t",quoting=csv.QUOTE_NONE)
        for row in records:
            identity=row["document"]
            if identity not in by_id:
                absent[identity]+=1
                continue
            d=by_id[identity]
            previous=selection[d.language].get(identity,(d,0))
            selection[d.language][identity]=d,previous[1]+1
    result=describe(selection)
    result["archived"] = archived["planned"]
    result["logical_exclusions_applied_to_A"]={"ids":len(absent),"rows":sum(absent.values())}
    if not absent:
        p=archived["planned"]
        a=result["overall"]
        assert (a["inputs_processed"],a["content_processed"],a["targets_processed"],a["inputs_unique"])==(
            p["input_tokens"],p["content_tokens"],p["targets"],p["unique_input"])
    return result


def suggest(rule,total,cells,quality,buckets):
    half=total//2
    caps=CAPS[rule]
    quotas={}
    limits={lang:{} for lang in LANGS}
    for _ in range(8):
        for lang in LANGS:
            sent,allocation,_=cell_flow(cells[lang],half,caps,rule,quality[lang],margin=TAIL*2,
                                        empirical_limits=limits[lang])
            if sent!=half:
                raise ValueError(f"{lang} cell capacity short by {half-sent}")
            quotas[lang]=allocation
        witness=allocate(buckets,quotas,half)
        repaired=False
        for lang in LANGS:
            filled=Counter()
            for d,n in witness[lang].values():
                filled[d.domain,d.family]+=d.inputs*n
            for cell,wanted in quotas[lang].items():
                if wanted-filled[cell]>1024:
                    limits[lang][cell]=filled[cell]
                    repaired=True
        if not repaired:
            break
    align(witness)
    metrics=describe(witness,caps)
    metrics["requested_for_discrete_witness"]=total
    return metrics,witness


def save_witness(witness, path):
    with path.open("xb") as out:
        with gzip.GzipFile(filename="",mode="wb",fileobj=out,mtime=0) as zipped:
            with io.TextIOWrapper(zipped,encoding="utf-8",newline="\n") as stream:
                for lang in LANGS:
                    for identity,(_,exposures) in sorted(witness[lang].items()):
                        stream.write(f"{lang}\t{identity}\t{exposures}\n")


def run():
    inventory=load(ROOT/"inventory.json")
    quality_data=load(ROOT/"quality.json")
    cells={lang:defaultdict(int) for lang in LANGS}
    for lang,domain,family,doc,content,inputs,targets in inventory["dimensions"]["cell"]:
        cells[lang][domain,family]+=inputs
    q={lang:defaultdict(float) for lang in LANGS}
    for row in quality_data["strata"]:
        lang,dom,fam=row["language"],row["domain"],row["family"]
        weights=row["input_share_estimate"]
        q[lang][dom,fam]+=(weights["A"]-.75*weights["C"])*row["universe_inputs"]/cells[lang][dom,fam]
    flat={(lang,d,f):n for lang in LANGS for (d,f),n in cells[lang].items()}
    with sqlite3.connect((ROOT/"train-metadata.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        buckets,docs=load_groups(db)
    upper={}
    benchmarks={}
    result={"A":historical_A(docs)}
    for rule,caps in CAPS.items():
        data=wp0.solve(flat,Q(1,2),domain_caps=caps,source_cap=FAMILY_CAP,exposures=4)
        ceiling=int(data["total"])
        upper[rule]=data
        # Avoid presenting a continuum corner as a packing proof. Start close to it.
        chosen=None
        for margin in (65536,262144,480400,1048576,4194304,16000000):
            try:
                chosen,witness=suggest(rule,((ceiling-margin)//2)*2,cells,q,buckets)
                break
            except (ValueError,AssertionError) as error:
                print(rule, margin, type(error).__name__, str(error), flush=True)
                continue
        if chosen is None:
            raise ValueError(f"no valid witness for {rule}")
        result[rule]=chosen
        save_witness(witness, ROOT/f"witness-{rule}.tsv.gz")
        print(rule,"continuous",ceiling,"actual",chosen["overall"]["inputs_processed"],flush=True)
    common=min(100_000_000, min(result[k]["overall"]["inputs_processed"] for k in CAPS)-100000)
    common=(common//2)*2
    for label in CAPS:
        try:
            benchmarks[label],_=suggest(label,common,cells,q,buckets)
            print(label,"common",benchmarks[label]["overall"]["inputs_processed"],flush=True)
        except ValueError as error:
            print(label,"common unavailable",str(error),flush=True)
    recommendation,recommended_rows=suggest("D",200_000_000,cells,q,buckets)
    save_witness(recommended_rows,ROOT/"witness-D-200m.tsv.gz")
    gpu=load(LAB/"artifacts/train/GEN02-PREP/benchmark.json")
    speed=gpu["sustained"]["tokens_s"]
    scenarios=[]
    for wanted in BUDGETS:
        case={"requested":wanted,"tokens_per_parameter":wanted/gpu["parameters"],
              "gpu_hours_at_measured_synthetic_rate":wanted/speed/3600,
              "gpu_hours_at_8000_to_4000":[wanted/8000/3600,wanted/4000/3600],
              "strategy":{},"hypothesis":{}}
        for label in ("A","B","C","D"):
            witness=result[label]["overall"]["inputs_processed"]
            ceiling=int(upper[label]["total"]) if label in upper else result[label]["archived"]["input_tokens"]
            case["strategy"][label]={"continuous_or_historical_bound":ceiling,"whole_doc_witness":witness,
                                     "not_feasible_even_continuous":wanted>ceiling,
                                     "deficit_from_upper_bound":max(0,wanted-ceiling),
                                     "deficit_from_witness":max(0,wanted-witness)}
        case["minimal_unique_addition"]={}
        for label in CAPS:
            case["minimal_unique_addition"][label]={}
            for lang in LANGS:
                sent,allocation,addition=cell_flow(cells[lang],wanted//2,CAPS[label],add_supply=True)
                assert sent==wanted//2
                case["minimal_unique_addition"][label][lang]={"processed_new":addition,
                    "unique_input_minimum":math.ceil(sum(addition.values())/4),
                    "unique_input_by_domain_rounded":{k:math.ceil(v/4) for k,v in addition.items()}}
        for lang in LANGS:
            exact={}
            for d,share in HYPOTHESIS.items():
                required=wanted//2*share//100
                available=4*sum(n for (dom,f),n in cells[lang].items() if dom==d)
                if required>available:
                    exact[d]={"processed_deficit":required-available,"unique_input_minimum":math.ceil((required-available)/4)}
            case["hypothesis"][lang]=exact
        scenarios.append(case)
    payload={"units":"Input tokens including BOS/EOS and repeated fragment boundaries; targets = content + EOS per exposure",
             "caps":CAPS,"family_cap":FAMILY_CAP,"named_author_cap":AUTHOR_CAP,
             "counts_by_strategy":result,"continuous":upper,"common_diagnostic_reference":common,
             "common_witnesses":benchmarks,"D_200m":recommendation,"hypothesis":HYPOTHESIS,"scenarios":scenarios,
             "benchmark":{"rate":speed,"parameters":gpu["parameters"],"run":gpu["sustained"],
                          "config":"historical BF16 RX 9060 XT; 512 context, 8192 input/update"}}
    with (ROOT/"mixtures.json").open("x",encoding="utf-8") as out:
        json.dump(payload,out,ensure_ascii=False,indent=2,default=wp0.serialize)
    print("common reference",common,"real", {k:b["overall"]["inputs_processed"] for k,b in benchmarks.items()})


if __name__=="__main__":
    run()
