// Usage: node build.cjs  (requires sharp, playwright and local Chrome)
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), sharp=require('sharp')
const {chromium}=require('playwright')
process.chdir(__dirname)
const photos={before:'d1563996251',after:'d1563996279',beef:'beef'}
const figures=vm.runInNewContext(fs.readFileSync('figures.js','utf8')+';foodLensFigures')
const colors={'--background':'#ffffff','--foreground':'#182d44','--muted-foreground':'#54657d','--viz-series-1':'#2374b7','--viz-series-2':'#c96a16','--viz-series-3':'#b3425f','--viz-series-4':'#73539e'}
function paint(s){
 s=s.replace(/var\((--[\w-]+)\)/g,(m,k)=>colors[k])
 while(s.includes('color-mix(')){
 const old=s
 s=s.replace(/color-mix\(in srgb,(#[a-f0-9]+) ([\d.]+)%,(#[a-f0-9]+)\)/ig,(m,c,a,b)=>'#'+[1,3,5].map(i=>Math.round(parseInt(c.slice(i,i+2),16)*a/100+parseInt(b.slice(i,i+2),16)*(1-a/100)).toString(16).padStart(2,'0')).join(''))
 if(old===s)throw new Error('unresolved color')
 }
 return s
}
async function run(){
 const out=path.resolve(__dirname,'../../../../outputs/model-walkthrough')
 fs.mkdirSync(out,{recursive:true})
 process.chdir(out)
 for(const dir of ['svg','png','assets','review'])fs.mkdirSync(dir,{recursive:true})
 let img={}
 for(const [id,name] of Object.entries(photos)){
 const file='assets/'+id+'.jpg'
 await sharp(path.join(__dirname,'../figures/src/images',name+'.png')).resize({width:500,withoutEnlargement:true}).jpeg({quality:91}).toFile(file)
 img[id]='data:image/jpeg;base64,'+fs.readFileSync(file).toString('base64')
 }
 const {pages,render}=figures(img)
 const browser=await chromium.launch({channel:'chrome',headless:true})
 try{
 const tab=await browser.newPage({viewport:{width:800,height:532},deviceScaleFactor:2})
 const all=[]
 const variants={'4':[0,1,2],'5b':[0,1,2],'8':[0,1]}
 for(const p of pages)for(const mode of variants[p.id]||[p.initial]){
 const order=String(all.length+1).padStart(2,'0')
 const nm=order+'-'+p.id+(p.choices.length?'-'+mode:'')
 const title=p.short+'    /    '+p.location
 let cap=p.caption
 if(p.id==='4')cap=['先固定总量分支，观察严格筛选下的食材清单。两条支路都从图像出发，最后才合并结果。','只放宽清单的筛选门槛，多找对 78 项，也多报了 104 项。热量不读这份清单，所以分数完全没动。','总量分支更新后，清单 F1 保持 68.71%。后续只给预测食材数 ≥ 4.5 的图再降阈值，F1 仅到 68.76%，未采用。'][mode]
 if(p.id==='5b')cap=['对照组也看过相同的前后两张照片，训练时各自与标注比较。两份单图损失之间没有连接。','新增的约束只在训练中出现。用两次预测之差对齐标注之差，同时保留每张图原有的监督。','部署时拿掉配对和所有损失。用户只拍一张照片，训练过的模型就可以独立估计整餐总量。'][mode]
 if(p.id==='8')cap=mode?'移除图片后，另用纯文本提示比较原句和乱序句。这里只比较两种词序，不能跨提示比较绝对分数。':'同样的句子换配另一张图，本地裁判给的流畅度就下降了。评测模块与描述生成模型彼此独立。'
 const diagram=render(p,mode,736,true).replace(/^<svg [^>]*>/,'').replace(/<\/svg>$/,'')
 const txt=(x,y,s,size,fill='#152e48',weight=500,anchor='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+fill+'" font-size="'+size+'" font-weight="'+weight+'">'+s+'</text>'
 let markup='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1600" height="1064" viewBox="0 0 800 532" role="img" aria-label="'+p.title+'" font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"><rect width="800" height="532" fill="#fff"/>'
 markup+=txt(32,25,'FOODLENS     /     '+title,12,'#286591',600)
 markup+=txt(768,25,order,13,'#5a6c80',600,'end')+txt(32,61,p.title,23,'#102f47',700)
 if(p.choices.length)markup+=txt(767,60,p.choices[mode],14,'#19638e',600,'end')
 markup+='<g transform="translate(32 '+(80+(368-p.height)/2)+')">'+diagram+'</g>'
 markup+='<path d="M32 458H768" stroke="#c2d1df"/>'+txt(32,485,cap,13.3,'#213e5b',500)+txt(32,514,'依据    '+p.source+(p.id==='4'&&mode===2?'  ·  第一轮验证 B':''),11.25,'#5b7085')+'</svg>'
 markup=paint(markup).replace(/ href="data:/g,' xlink:href="data:')
 fs.writeFileSync('svg/'+nm+'.svg',markup)
 all.push({nm,markup:markup.replace(/fl-head(\d+)/g,nm+'-head$1').replace(/flpic/g,nm+'-pic')})
 }
 const css='<style>@page{size:800px 532px;margin:0}html,body{margin:0;padding:0}main{display:block;width:800px;height:532px;break-after:page}main:last-child{break-after:auto}svg{display:block;width:100%;height:auto}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}</style>'
 await tab.setContent('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FoodLens · 逐幕看模型</title>'+css+all.map(s=>'<main>'+s.markup+'</main>').join('')+'</html>')
 await tab.evaluate(()=>document.fonts.ready)
 const errors=await tab.evaluate(()=>Array.from(document.querySelectorAll('main')).map((wrap,k)=>{
 const b=wrap.getBoundingClientRect(),ts=Array.from(wrap.querySelectorAll('text')).map(el=>({a:el.textContent,r:el.getBoundingClientRect()}))
 let msg=[]
 for(let [j,{a,r}]of ts.entries()){
 if(r.right>b.right-1||r.left<b.left||r.top<b.top||r.bottom>b.bottom)msg.push('bounds '+a)
 for(let {a:t,r:s} of ts.slice(j+1))if(Math.min(r.right,s.right)-Math.max(r.left,s.left)>2&&Math.min(r.bottom,s.bottom)-Math.max(r.top,s.top)>3)msg.push(a+' / '+t)
 }
 return [k+1,msg]
 }).filter(a=>a[1].length))
 console.log('layout',JSON.stringify(errors))
 await tab.pdf({path:'FoodLens-模型逐幕拆解.pdf',printBackground:true,preferCSSPageSize:true})
 const thumb=[]
 for(const [i,s] of all.entries()){
 const f='png/'+s.nm+'.png'
 await tab.locator('main').nth(i).screenshot({path:f,animations:'disabled'})
 const small=await sharp(f).resize(800).png().toBuffer()
 fs.writeFileSync('review/'+s.nm+'.png',small)
 thumb.push({input:await sharp(f).resize(438).png().toBuffer(),left:i%3*442,top:Math.floor(i/3)*298})
 }
 await sharp({create:{width:1326,height:Math.ceil(all.length/3)*298,channels:3,background:'#d9e3e9'}}).composite(thumb).png().toFile('review/index.png')
 console.log('rendered',all.length,'pages')
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
