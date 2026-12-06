"""Stratified, deterministic quality sample of admitted TRAIN only. No classifier."""
from collections import Counter, defaultdict
from hashlib import blake2b
from heapq import heappush, heapreplace
from pathlib import Path
from statistics import mean
import json
import re
import sqlite3
import unicodedata

from tokenizers import Tokenizer

from catalog import CONTROL, R1, ROOT, Reader, digest, load, plan
from llm_lab.data.v2.g12_catalog import token_words

SAMPLE_SEED = b"P6.1/quality/20261205"
LIMIT = 20
HTML = re.compile(r"<[a-z/][^>]*>|&(?:nbsp|amp|lt|gt|quot|#\d+);|\[\[[^\]]+\]\]|\{\{[^{}]+\}\}", re.I)
NAV = re.compile(r"(?im)^\s*(?:navigation|menu|breadcrumb|skip to|volver al inicio|búsqueda|buscar|inicio\s*[>|]|table of contents|índice\s*$|next page|página siguiente|related articles|artículos relacionados)")
REF = re.compile(r"(?im)^\s*(references|bibliography|bibliografía|referencias|works cited|fuentes)\s*[:\.]?\s*$")
EDU = re.compile(r"(?i)\b(for example|because|therefore|thus|why does|that is|por ejemplo|porque|por tanto|por lo tanto|es decir|de ahí que|consid[eé]rese|consideremos)\b")
WORKED = re.compile(r"(?i)\b(worked example|example\s+[\d.]+|solution[:.]?|step [1-9]|exercise\s+[\d.]+|ejemplo\s+[\d.]+|soluci[oó]n[:.]?|paso [1-9]|ejercicio\s+[\d.]+)\b")
NARRATIVE = re.compile(r"(?m)^\s*(?:[—–]|[“«])\s*\w|\b(?:dijo|preguntó|respondió|whispered|asked|replied)\b",re.I)
ADMIN = re.compile(r"(?i)\b(?:whereas|pursuant to|hereby|section \d+|article \d+|artículo \d+|de conformidad con|en virtud de|disposición adicional)\b")
STOP = set(("the and of to in is a for that was as on it be are by with at or de la el y en a los las un una para "
            "es con se del que por al su o como más fue son lo sus ha este esta").split())


def sample(connection):
    buckets = defaultdict(list)
    universe = Counter()
    tokens = Counter()
    for row in connection.execute("SELECT id,language,domain,source,family,group_id,inputs FROM docs"):
        key = row["language"],row["domain"],row["source"],row["family"]
        universe[key]+=1
        tokens[key]+=row["inputs"]
        priority=int.from_bytes(blake2b(row["id"].encode(), key=SAMPLE_SEED, digest_size=8).digest())
        slot=buckets[key]
        value=(-priority,row["id"],row["group_id"],row["inputs"])
        if len(slot)<LIMIT:
            heappush(slot,value)
        elif value>slot[0]:
            heapreplace(slot,value)
    return buckets,universe,tokens


def metrics(text,domain):
    words=token_words(text)
    n=len(words) or 1
    lines=text.splitlines()
    bad=text.count("�")+sum(unicodedata.category(ch)=="Cc" and ch not in "\n\r\t" for ch in text)
    shingles=[tuple(words[i:i+5]) for i in range(len(words)-4)]
    repeat=(len(shingles)-len(set(shingles)))/max(1,len(shingles))
    paragraph=[re.sub(r"\s+"," ",p).strip().casefold() for p in re.split(r"\n\s*\n",text) if len(p.strip())>30]
    paragraph_repeat=1-len(set(paragraph))/len(paragraph) if paragraph else 0.0
    ref=REF.search(text)
    reference_tail=(len(text)-ref.start())/max(1,len(text)) if ref else 0.0
    markup=len(HTML.findall(text))*1000/n
    nav=len(NAV.findall(text))/max(1,len(lines))
    education=len(EDU.findall(text))*1000/n
    worked=len(WORKED.findall(text))*1000/n
    narrative=len(NARRATIVE.findall(text))*1000/n
    administrative=len(ADMIN.findall(text))*1000/n
    index_lines=sum(bool(re.search(r"\.{3,}\s*\d+\s*$|^\s*\d+(?:\.\d+){1,5}\s+\S", line)) for line in lines)
    index_ratio=index_lines/max(1,len(lines))
    lexical=sum(word not in STOP for word in words)/n
    windows=[words[p:p+200] for p in range(0,len(words),200) if len(words[p:p+200])==200]
    diversity=mean(len(set(chunk))/200 for chunk in windows) if windows else len(set(words))/n
    flags=[]
    rules={
        "corruption":bad>=3 or bad/max(1,len(text))>=.003,
        "html_or_wikitext":markup>=15,
        "navigation":nav>=.15,
        "bibliography_tail":reference_tail>=.24,
        "index":index_ratio>=.20,
        "internal_repeat":repeat>=.22 or paragraph_repeat>=.20,
        "administrative_redundancy":domain=="government" and administrative>=12 and repeat>=.12,
    }
    flags=[key for key,v in rules.items() if v]
    explain=(education>=4 and worked>=1) or (domain=="prose" and narrative>=4 and len(words)>=120)
    grade="C" if len(flags)>=2 or rules["corruption"] else ("A" if not flags and explain else "B")
    return {"words":len(words),"type_token_ratio_standard_200":diversity,"non_stopword_proxy":lexical,
            "repeat_5gram_share":repeat,"repeated_paragraph_share":paragraph_repeat,
            "replacement_or_controls":bad,"markup_per_1000":markup,"navigation_line_share":nav,
            "bibliography_tail_share":reference_tail,"index_line_share":index_ratio,
            "explanatory_per_1000":education,"worked_example_per_1000":worked,
            "narrative_per_1000":narrative,"administrative_per_1000":administrative,
            "flags":flags,"class":grade}


def main():
    db=sqlite3.connect((ROOT/"train-metadata.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    db.row_factory=sqlite3.Row
    manifest=load(R1/"manifest.json")
    roots={"base":Path(manifest["base"]["blobs"]),"adiciones":R1/"blobs"}
    reader=Reader(db,roots)
    tpath=CONTROL/"work/extra/tokenizer/tokenizer.json"
    assert digest(tpath)=="1f676a25f594728fcd2c13c8d764cdd9702f47274d96f1cd2d48f179605d7c42"
    tok=Tokenizer.from_file(str(tpath))
    buckets,universe,inventory=sample(db)
    strata=[]
    probes=[]
    excerpts=[]
    flagged=Counter()
    target_mismatches=[]
    for (lang, domain, source, family), bucket in sorted(buckets.items()):
        key=(lang, domain, source, family)
        entries=[]
        for _, identity, group, inputs in sorted(bucket, reverse=True):
            row=db.execute("SELECT bytes,content,inputs,targets,origin FROM docs WHERE id=?",(identity,)).fetchone()
            data=reader.bytes_for(identity)
            try:
                text=data.decode("utf-8")
            except UnicodeDecodeError:
                text=data.decode("utf-8",errors="replace")
            score=metrics(text,domain)
            ids=tok.encode(text,add_special_tokens=False).ids
            content_ok=len(ids)==row["content"]
            if not content_ok:
                target_mismatches.append({"id":identity,"origin":row["origin"],"stored":row["content"],"measured":len(ids)})
            held_tokens=[1,*ids,2]
            transitions=len(held_tokens)-1
            windows=[held_tokens[start:start+plan.CONTEXT] for start in range(0,transitions,plan.CONTEXT-1)]
            assert sum(len(chunk)-1 for chunk in windows)==transitions
            if content_ok:
                assert row["targets"]==transitions and row["inputs"]==sum(map(len,windows))
            entry={"id":identity,"group":group,"language":lang,"domain":domain,"source":source,"family":family,
                   "inputs":inputs,**score}
            entries.append(entry)
            flagged.update(score["flags"])
            probes.append({**entry,"content_tokens_check":content_ok})
            if len(excerpts)==0 or not any(i["language"]==lang and i["domain"]==domain for i in excerpts):
                # First draw in a deterministic subset for a bounded qualitative comparison.
                excerpts.append({"id":identity,"language":lang,"domain":domain,"source":source,
                                 "prefix":" ".join(text.split())[:380],"auto_class":score["class"]})
        counts=Counter(e["class"] for e in entries)
        weighted={grade:sum(e["inputs"] for e in entries if e["class"]==grade)/sum(e["inputs"] for e in entries)
                  for grade in ("A","B","C")}
        strata.append({"language":lang,"domain":domain,"source":source,"family":family,
                       "universe_docs":universe[key],"universe_inputs":inventory[key],"n":len(entries),
                       "sample_groups":len({e["group"] for e in entries}),
                       "classes":dict(counts),"input_share_estimate":weighted})
    total_docs=sum(universe.values())
    total_input=sum(inventory.values())
    ratio_doc={g:sum(r["universe_docs"]*r["classes"].get(g,0)/r["n"] for r in strata)/total_docs for g in "ABC"}
    ratio_input={g:sum(r["universe_inputs"]*r["input_share_estimate"][g] for r in strata)/total_input for g in "ABC"}
    result={"strata":strata,"sample_documents":len(probes),"sample_groups":len({r["group"] for r in probes}),
            "seed":SAMPLE_SEED.decode(),"draw":"simple random without replacement via fixed hash within language/domain/source; proportional reweighting below",
            "class_share_doc_weighted":ratio_doc,"class_share_token_weighted_approximate":ratio_input,
            "flagged":dict(flagged),"target_mismatches":target_mismatches,
            "cache_contract":"BPE loaded from local pinned tokenizer; source-aware read with hash, BOS/EOS and windows at stride 511 measured in memory; no cache"}
    for name,value in (("quality.json",result),("quality-sample.json",probes),("quality-private-snippets.json",excerpts)):
        with (ROOT/name).open("x",encoding="utf-8") as out:
            json.dump(value,out,ensure_ascii=False,indent=2)
    print("quality",len(probes),len(strata),"count mismatches",len(target_mismatches))


if __name__=="__main__":
    main()
