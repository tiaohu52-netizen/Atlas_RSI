//! Select an experimental object separately from the scientific question.
use super::{read_request,work_root};
use crate::{Args,Fault,jsonio};
use serde_json::{Value,json};
use std::path::{Path,PathBuf};

pub(super) fn run(args:&Args,cwd:&Path)->Result<(),Fault>{
    let path=std::env::var_os("ATLAS_RESEARCH_CONTEXT").filter(|v|!v.is_empty())
        .map_or_else(||work_root(cwd).join("atlas-context.json"),|p|cwd.join(p));
    if args.flag("model").is_none() && args.flag("session").is_none() && args.flag("collection").is_none() {
        if args.flag("frame").is_some() || args.flag("text").is_some() || args.flag("device").is_some(){
            return Err(Fault::Usage("请为输入选择模型或驻留会话".into()));
        }
        let current:Value=if path.is_file(){jsonio::read_json(&path)?}else{Value::Null};
        return jsonio::emit(args,&json!({"path":path,"current":current}));
    }
    if args.flag("text").is_some() && args.flag("frame").is_some(){
        return Err(Fault::Usage("请选择文本或完整前向输入".into()));
    }
    let mut context=json!({});
    if let Some(collection)=args.flag("collection"){context["collections"]=json!([collection]);}
    if let Some(spec)=args.flag("model"){
        let name=spec.strip_prefix("hf:").unwrap_or(spec);
        let local=cwd.join(PathBuf::from(name));
        context["model"]=if local.exists(){
            json!(format!("{}{}",if spec.starts_with("hf:") {"hf:"} else {""},local.display()))
        }else{json!(spec)};
    }
    if let Some(frame)=args.flag("frame"){
        let value:Value=read_request(frame)?;
        context["frame"]=if value.is_array(){json!({"input_ids":value})}else{value};
    }
    for key in ["text","device","session","revision"]{
        if let Some(value)=args.flag(key){context[key]=json!(value);}
    }
    if args.flag("session").is_some(){context["session_root"]=json!(super::task_root(cwd,args.flag("root")));}
    jsonio::write_json(&path,&context)?;
    jsonio::emit(args,&json!({"path":path,"current":context}))
}
