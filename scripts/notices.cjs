const fs=require("node:fs")
const path=require("node:path")
const deps=require("../package-lock.json").packages
const sections=[]
for(const [folder,p] of Object.entries(deps)){
 if(!folder||p.dev||!fs.existsSync(folder))continue
 for(const file of fs.readdirSync(folder)){
 if(!/^(license|licence|copyright|notice|ofl)([.\-_]|$)/i.test(file))continue
 const target=path.join(folder,file)
 if(!fs.statSync(target).isFile())continue
 sections.push(folder.split('node_modules/').pop()+" "+p.version+"\n"+fs.readFileSync(target,"utf8"))
 }
}
if(fs.existsSync("out/index.html"))fs.writeFileSync("out/third-party-notices.txt",sections.join("\n\n"))
