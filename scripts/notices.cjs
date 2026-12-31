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
for(const dir of ["out",".tmp/pages"]){
 if(fs.existsSync(dir+"/index.html"))fs.writeFileSync(dir+"/third-party-notices.txt",sections.join("\n\n"))
}
if(fs.existsSync(".tmp/pages/index.html"))fs.writeFileSync(".tmp/pages/.nojekyll","")
