// Run against a locally served production build using the system Edge browser.
import { chromium } from 'playwright-core'
import { strict as assert } from 'node:assert'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {execFileSync} from 'node:child_process'

const browser = await chromium.launch({channel:'msedge',headless:true,args:['--enable-unsafe-swiftshader']})
try {
 const page=await browser.newPage({viewport:{width:1440,height:900}})
 const errors=[]
 await page.addInitScript(()=>{
  const gl=WebGL2RenderingContext.prototype
  const draw=gl.drawElements
  window.framesDrawn=0
  let counted=false
  gl.drawElements=function(...args){
   if(!counted && this.canvas.isConnected){
    counted=true
    window.framesDrawn++
    requestAnimationFrame(()=>{counted=false})
   }
   return draw.apply(this,args)
  }
 })
 page.setDefaultTimeout(12000)
 page.on('pageerror',e=>errors.push(e.stack||e.message))
 page.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,200))})
 const button=name=>page.getByRole('button',{name,exact:true})
 const start=performance.now()
 await page.goto('http://127.0.0.1:8000')
 await page.waitForSelector('.physiology strong')
 await page.waitForFunction(()=>!document.querySelector('.play').disabled)
 await page.locator('.spot').first().waitFor()
 console.log('Ready ms',Math.round(performance.now()-start))
 await page.waitForTimeout(900)
 await page.setViewportSize({width:1672,height:941})
 await page.waitForTimeout(800)
 await page.screenshot({path:join(tmpdir(),'genkix-desktop.png')})
 await page.setViewportSize({width:1440,height:900})
 await page.waitForTimeout(800)
 console.log('canvas',await page.locator('canvas').count(),errors)
 assert.equal(await page.locator('.spot').count(),5)
 const pulses=()=>page.evaluate(()=>document.getAnimations().filter(a=>a.animationName==='pulse'&&a.playState==='running').length)
 assert.ok(await pulses()>=5)
 await page.getByText('Synthetic demo',{exact:true}).first().waitFor({state:'attached'})
 await button('Play').click()
 console.log('WebGL FPS',await page.evaluate(async()=>{
  const start=performance.now(),n=window.framesDrawn
  await new Promise(resolve=>setTimeout(resolve,6000))
  return (window.framesDrawn-n)*1000/(performance.now()-start)
 }))
 const cdp=await browser.newBrowserCDPSession()
 const ids=(await cdp.send('SystemInfo.getProcessInfo')).processInfo.map(p=>p.id)
 console.log('Edge working set MiB',execFileSync('powershell.exe',['-NoProfile','-Command',
  '(Get-Process -Id '+ids.join(',')+' -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum / 1MB'
 ],{encoding:'utf8'}))
 await button('Stop and rewind').click()
 await page.locator('input[type=range]').fill('59')
 const point=async()=>page.locator('.spot').first().boundingBox()
 const first=await point()
 await button('Toggle auto-rotation').click()
 await page.waitForTimeout(950)
 assert.notEqual((await point()).x,first.x)
 await button('Reset camera').click()
 await button('Fullscreen sensor map').click()
 await page.waitForFunction(()=>!!document.fullscreenElement)
 await button('Fullscreen sensor map').click()
 await page.waitForFunction(()=>!document.fullscreenElement)
 await page.waitForTimeout(500)
 const area=await page.locator('canvas').boundingBox()
 const x=area.x+area.width*.35,y=area.y+area.height*.58
 for(const gesture of ['rotate','pan','zoom']){
  const before=await point()
  await page.mouse.move(x,y)
  if(gesture==='zoom')await page.mouse.wheel(0,-250)
  else{
   const opts={button:gesture==='pan'?'right':'left'}
   await page.mouse.down(opts)
   await page.mouse.move(x+80,y+20,{steps:5})
   await page.mouse.up(opts)
  }
  await page.waitForTimeout(500)
  assert.notDeepEqual(await point(),before,gesture)
 }
 await button('Reset camera').click()
 await button('Next minute').click()
 await page.getByText('09:00',{exact:true}).first().waitFor()
 await button('Play').click()
 await page.waitForTimeout(1150)
 await button('Pause').click()
 assert.ok(Number(await page.locator('input[type=range]').inputValue())>60)
 await button('Previous minute').click()
 await page.getByLabel('Playback speed').selectOption('4')
 await button('Stop and rewind').click()
 assert.equal(await page.locator('input[type=range]').inputValue(),'0')
 await button('Play').click()
 await page.waitForFunction(()=>Number(document.querySelector('input[type=range]').value)>=3)
 await button('Pause').click()
 await page.locator('input[type=range]').fill('239')
 await button('Live replay').click()
 await page.getByText(/Assessment marker reached/).waitFor()
 await page.locator('nav').getByRole('button',{name:'Overview'}).click()
 await page.locator('input[type=range]').fill('59')
 await button('Toggle 2D fallback').click()
 await page.locator('.silhouette').waitFor()
 await button('Inspect Respiration').click()
 assert.match(await page.locator('.hot-readout').innerText(),/Respiration/)
 await button('Edit layout').click()
 const handle=await page.locator('.widget.physiology .react-resizable-handle').boundingBox()
 await page.mouse.move(handle.x+24,handle.y+24)
 await page.mouse.down()
 await page.mouse.move(handle.x+24,handle.y+180,{steps:8})
 await page.mouse.up()
 await page.waitForTimeout(450)
 const saved=await page.evaluate(()=>localStorage.getItem('genkix.layout.v2'))
 assert.ok(saved&&JSON.parse(saved).find(x=>x.i==='physiology').h>13)
 await page.reload()
 await page.waitForSelector('.widget.physiology')
 assert.ok((await page.locator('.widget.physiology').boundingBox()).height>300)
 await button('Edit layout').click()
 const grip=await page.locator('.widget.stream .grip').boundingBox()
 await page.mouse.move(grip.x+60,grip.y+40)
 await page.mouse.down()
 await page.mouse.move(grip.x+60,100,{steps:12})
 await page.mouse.up()
 await page.waitForTimeout(500)
 const layout=()=>page.evaluate(()=>JSON.parse(localStorage.getItem('genkix.layout.v2')))
 const moved=await layout()
 assert.equal(moved.find(w=>w.i==='stream').y,0)
 assert.ok(moved.every(w=>Object.keys(w).sort().join()==='h,i,w,x,y'))
 await page.reload()
 await page.waitForSelector('.widget.stream')
 assert.deepEqual(await layout(),moved)
 assert.ok((await page.locator('.widget.stream').boundingBox()).y<(await page.locator('.widget.physiology').boundingBox()).y)
 await button('Display settings').click()
 await button('Reset layout').click()
 for(const name of ['Sensors','Fatigue analysis','Forecasting','Explainability','Data quality','Wellness']){
  await button(name).click()
  await page.locator('.sheet h2').first().waitFor()
 }
 await button('Run wellness rules').click()
 await page.getByText('No action').waitFor()
 await page.locator('fieldset select').selectOption('5')
 await button('Run wellness rules').click()
 await page.locator('article a').first().waitFor()
 await page.locator('nav').getByRole('button',{name:'Overview'}).click()
 await page.setViewportSize({width:390,height:844})
 await page.locator('.stack .spot').first().waitFor()
 await page.getByText('3D Biometric Explorer',{exact:true}).waitFor()
 assert.match(await page.locator('.legend').innerText(),/bpm.*ms.*°C.*steps\/min/s)
 const tag=await page.locator('.stage-tag').boundingBox()
 assert.ok(tag.x+tag.width<(await page.locator('.expand').boundingBox()).x)
 await page.waitForTimeout(500)
 await page.screenshot({path:join(tmpdir(),'genkix-mobile.png'),fullPage:true})
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390)
 assert.ok((await page.locator('.transport').boundingBox()).y<(await page.locator('.widget.physiology').boundingBox()).y)
 await page.addInitScript(()=>{
  const original=HTMLCanvasElement.prototype.getContext
  HTMLCanvasElement.prototype.getContext=function(k,...args){return k==='webgl2'?null:original.call(this,k,...args)}
 })
 await page.emulateMedia({reducedMotion:'reduce'})
 await page.reload()
 await page.locator('.silhouette').waitFor()
 assert.equal(await page.locator('.effects').count(),0)
 assert.equal(await pulses(),0)
 await page.locator('.silhouette svg').waitFor()
 await button('Inspect Respiration').click()
 await page.waitForSelector('.physiology strong')
 await page.screenshot({path:join(tmpdir(),'genkix-svg.png'),fullPage:true})
 assert.deepEqual(errors,[])
 console.log('Browser checks passed',tmpdir())
}finally{await browser.close()}
