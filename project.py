"""Incident-priority classifier: tiny native Transformers model, no model downloads."""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path

# Set before imports: this project must never fetch remote checkpoints or send telemetry.
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
LABELS=("routine","degraded","critical")
CUES={
 "routine":("scheduled maintenance","documentation update","planned inspection","minor adjustment"),
 "degraded":("intermittent errors","slow response","elevated latency","partial failure"),
 "critical":("service outage","all users blocked","database unavailable","complete failure"),
}
ASSETS=("billing service","reporting service","inventory service","search service")
TRAIN_FORMATS=("Ticket: {asset} reports {cue}.", "{cue} detected in {asset}.", "Operator notes {cue} for {asset}.")
TEST_FORMATS=("New incident on {asset}: observe {cue}.", "Please review {asset} after {cue}.")
MAX_LENGTH=28

def make_dataset():
    """Each split has disjoint templates, shared vocabulary, balanced labels."""
    def generate(formats,split):
        return [{"text":f.format(asset=a,cue=c),"label":i,"group":f"{split}-{k}"}
                for k,f in enumerate(formats) for i,label in enumerate(LABELS)
                for a in ASSETS for c in CUES[label]]
    train,test=generate(TRAIN_FORMATS,"train"),generate(TEST_FORMATS,"test")
    assert set(x["text"] for x in train).isdisjoint(x["text"] for x in test)
    assert set(x["group"] for x in train).isdisjoint(x["group"] for x in test)
    return train,test

def native_imports():
    import torch
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, processors
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast
    return torch,Tokenizer,models,trainers,pre_tokenizers,normalizers,processors,BertConfig,BertForSequenceClassification,PreTrainedTokenizerFast

def build_tokenizer(train):
    _,Tokenizer,models,trainers,pre_tokenizers,normalizers,processors,_,_,Fast=native_imports()
    t=Tokenizer(models.WordLevel(unk_token="[UNK]"))
    t.normalizer=normalizers.Lowercase(); t.pre_tokenizer=pre_tokenizers.Whitespace()
    t.train_from_iterator((r["text"] for r in train),trainers.WordLevelTrainer(special_tokens=["[PAD]","[UNK]","[CLS]","[SEP]"]))
    t.post_processor=processors.TemplateProcessing(single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]",t.token_to_id("[CLS]")),("[SEP]",t.token_to_id("[SEP]"))])
    return Fast(tokenizer_object=t,unk_token="[UNK]",pad_token="[PAD]",cls_token="[CLS]",sep_token="[SEP]")

def encode(tokenizer,texts):
    return tokenizer(texts,return_tensors="pt",padding=True,truncation=True,max_length=MAX_LENGTH)

def train_model(epochs=16,seed=23):
    if epochs<1: raise ValueError("epochs must be positive")
    torch,*_,Config,Model,_Fast=native_imports()
    torch.manual_seed(seed); torch.set_num_threads(1)
    train,test=make_dataset(); tok=build_tokenizer(train)
    config=Config(vocab_size=len(tok),hidden_size=48,num_hidden_layers=2,num_attention_heads=4,
        intermediate_size=96,max_position_embeddings=64,num_labels=len(LABELS),
        pad_token_id=tok.pad_token_id,hidden_dropout_prob=0.0,attention_probs_dropout_prob=0.0,
        id2label=dict(enumerate(LABELS)),label2id={s:i for i,s in enumerate(LABELS)})
    model=Model(config).cpu()
    enc=encode(tok,[r["text"] for r in train]); y=torch.tensor([r["label"] for r in train])
    opt=torch.optim.AdamW(model.parameters(),lr=0.004)
    rng=random.Random(seed); loss_history=[]; model.train()
    for epoch in range(epochs):
        order=list(range(len(train))); rng.shuffle(order); total=0.0
        for k in range(0,len(order),24):
            indices=order[k:k+24]
            batch={key:val[indices] for key,val in enc.items()}
            out=model(**batch,labels=y[indices]); opt.zero_grad(); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=float(out.loss.detach())*len(indices)
        loss_history.append(total/len(train))
    return model,tok,train,test,loss_history

def predict(model,tokenizer,texts):
    if not texts or any(not isinstance(t,str) or not t.strip() for t in texts):
        raise ValueError("provide nonempty incident text strings")
    torch,*_=native_imports(); model.eval()
    with torch.no_grad():
        prob=model(**encode(tokenizer,texts)).logits.softmax(-1)
    return [{"text":t,"priority":LABELS[int(p.argmax())],"confidence":round(float(p.max()),6),
             "probabilities":{l:round(float(p[i]),6) for i,l in enumerate(LABELS)}} for t,p in zip(texts,prob)]

def keyword_baseline(text):
    """Oracle-like teaching comparator because the synthetic generator uses these phrases."""
    matches=[label for label,cues in CUES.items() if any(cue in text.lower() for cue in cues)]
    return matches[0] if len(matches)==1 else None

def evaluate(model,tokenizer,rows):
    predictions=predict(model,tokenizer,[x["text"] for x in rows])
    matrix=[[0 for _ in LABELS] for _ in LABELS]
    for r,p in zip(rows,predictions): matrix[r["label"]][LABELS.index(p["priority"])]+=1
    correct=sum(matrix[i][i] for i in range(len(LABELS)))
    wrong_confident=sum(p["priority"]!=LABELS[r["label"]] and p["confidence"]>=.90 for r,p in zip(rows,predictions))
    oracle_correct=sum(keyword_baseline(r["text"])==LABELS[r["label"]] for r in rows)
    return {"rows":len(rows),"correct":correct,"accuracy":round(correct/len(rows),6),
            "macro_recall":round(sum(matrix[i][i]/sum(matrix[i]) for i in range(len(LABELS)))/len(LABELS),6),
            "labels":LABELS,"confusion_matrix_rows_true":matrix,"high_confidence_errors_ge_0_90":wrong_confident,"generator_cue_rule_accuracy":oracle_correct/len(rows)}

def save_bundle(model,tokenizer,path):
    path=Path(path); path.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(path); tokenizer.save_pretrained(path)
    return path

def load_bundle(path):
    _,*_,Model,Fast=native_imports()
    path=Path(path)
    if not path.is_dir(): raise ValueError("model path must be an existing local directory")
    return Model.from_pretrained(path,local_files_only=True),Fast.from_pretrained(path,local_files_only=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    p=parser.add_subparsers(dest="command",required=True)
    d=p.add_parser("demo"); d.add_argument("--epochs",type=int,default=16); d.add_argument("--seed",type=int,default=23)
    d.add_argument("--save-dir",type=Path)
    q=p.add_parser("predict"); q.add_argument("--model-dir",type=Path,required=True);q.add_argument("text",nargs="+")
    args=parser.parse_args()
    if args.command=="demo":
        model,tok,train,test,loss=train_model(args.epochs,args.seed)
        result={"data":"original synthetic educational incident templates (not real tickets)",
                "training_templates":len({x["group"] for x in train}),"held_out_templates":len({x["group"] for x in test}),
                "seed":args.seed,"epochs":args.epochs,"parameters":sum(p.numel() for p in model.parameters()),
                "train_loss_start":round(loss[0],6),"train_loss_end":round(loss[-1],6),
                "train":evaluate(model,tok,train),"held_out":evaluate(model,tok,test),
                "majority_baseline_accuracy":1/3,"warning":"Synthetic shared lexical cues make the generator-cue rule an oracle-like comparator. Model confidence is not calibrated; never dispatch automatically.","example_predictions":predict(model,tok,["Service outage in billing service","Scheduled maintenance for inventory service","Intermittent errors on reporting service"])}
        if args.save_dir:
            save_bundle(model,tok,args.save_dir); result["saved_bundle"]=str(args.save_dir)
        print(json.dumps(result,indent=2))
    else:
        model,tok=load_bundle(args.model_dir);print(json.dumps(predict(model,tok,args.text),indent=2))

if __name__=="__main__":main()
