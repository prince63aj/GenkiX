import {Canvas,useFrame,useThree} from '@react-three/fiber'
import {OrbitControls,useGLTF} from '@react-three/drei'
import {useEffect,useMemo,useRef} from 'react'
import * as T from 'three'
import {channels,keys,type Channel} from './data'
import type {SceneProps} from './Stage'

const vertex = `
varying vec3 p;
varying vec3 n;
void main(){
 p=position;
 n=normalMatrix*normal;
 gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`
const fragment = `
varying vec3 p;
varying vec3 n;
uniform float time;
uniform float effects;
void main(){
 vec3 normal=normalize(n);
 float rim=pow(1.-abs(normal.z),1.65);
 float key=max(0.,dot(normal, normalize(vec3(-.7,.7,.45))));
 float fade=.36*smoothstep(-.22,.45,p.x-.22*p.y);
 vec3 blue=mix(vec3(.01,.75,1.),vec3(.16,.42,1.),fade);
 float scan=exp(-abs(p.y-sin(time*.62)*1.04)*38.)*effects;
 float grid=.5+.5*cos(p.y*720.);
 vec3 color=blue*(.13+.23*key+rim*1.32+scan*.56+grid*.06);
 color+=vec3(.06,.42,.53)*rim*rim;
 gl_FragColor=vec4(color, .77+rim*.22);
}`
const positions:Record<Channel,[number,number,number]>={
 HR:[.106,.52,.089],HRV:[-.31,.20,.13],RESP:[-.117,.416,.085],
 SkinTemperature:[.308,.19,.15],Steps:[.145,-.52,0]
}
// Fixed visual paths follow the body. Their speed is independent of the replay.
const links=new Float32Array(keys.filter(k=>k!=='HR').flatMap(k=>[...positions.HR,...positions[k]]))
const linkVertex=`
varying float along;
void main(){
 along=float(gl_VertexID % 2);
 gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`
const linkFragment=`
uniform float time;
varying float along;
void main(){
 float glow=smoothstep(.58,1.,fract(along*3.-time*.85));
 gl_FragColor=vec4(.35,.97,1.,.27+.7*glow);
}`
function Clock({fps,onFail}:{fps:number;onFail:()=>void}){
 const advance=useThree(s=>s.advance)
 const canvas=useThree(s=>s.gl.domElement)
 const seconds=useRef(0)
 useEffect(()=>{
  canvas.addEventListener('webglcontextlost',onFail)
  return ()=>canvas.removeEventListener('webglcontextlost',onFail)
 },[canvas,onFail])
 useEffect(()=>{
  let id=0,last=0,visible=false
  const loop=(now:number)=>{
   if(now-last>=1000/fps-.7){
    seconds.current+=Math.min(.1,(now-last)/1000);last=now
    advance(seconds.current)
   }
   id=requestAnimationFrame(loop)
  }
  const resume=()=>{
   cancelAnimationFrame(id)
   last=performance.now()
   if(visible&&!document.hidden)id=requestAnimationFrame(loop)
  }
  const observer=new IntersectionObserver(entries=>{
   visible=entries[entries.length-1].isIntersecting
   resume()
  })
  observer.observe(canvas)
  document.addEventListener('visibilitychange',resume)
  return ()=>{
   observer.disconnect()
   document.removeEventListener('visibilitychange',resume)
   cancelAnimationFrame(id)
  }
 },[advance,canvas,fps])
 return null
}
type Markers=React.RefObject<Partial<Record<Channel,HTMLButtonElement>>>
function Body({effects,auto,pins,reset,onManual,markers}:SceneProps & {markers:Markers}){
 const {scene}=useGLTF('/human.glb')
 const geometry=useMemo(()=>{
  const g=(scene.children[0] as T.Mesh).geometry.clone()
  // Relax the source A-pose around each shoulder and narrow the stance.
  const point=g.attributes.position
  for(let i=0;i<point.count;i++){
   const x=point.getX(i),y=point.getY(i),u=Math.abs(x)
   if(u>.21&&y>.02){
    const angle=-.48*T.MathUtils.smoothstep(u,.21,.32)
    const a=u-.22,b=y-.6
    point.setXY(i,Math.sign(x)*(.22+a*Math.cos(angle)-b*Math.sin(angle)),.6+b*Math.cos(angle)+a*Math.sin(angle))
   }else if(y<0){
    point.setX(i,x-Math.sign(x)*.125*T.MathUtils.smoothstep(-y,0,1))
   }
  }
  if(!g.attributes.normal)g.computeVertexNormals()
  return g
 },[scene])
 const uniforms=useMemo(()=>({time:{value:0},effects:{value:0}}),[])
 const ring=useRef<T.Mesh>(null)
 const body=useRef<T.Group>(null)
 const projected=useMemo(()=>new T.Vector3(),[])
 const platform=useRef<T.Group>(null)
 useEffect(()=>()=>geometry.dispose(),[geometry])
 const camera=useThree(s=>s.camera)
 const size=useThree(s=>s.size)
 const controls=useRef<React.ComponentRef<typeof OrbitControls>>(null)
 useEffect(()=>{
  const distance=Math.max(3.76,2.3*size.height/size.width)
  controls.current?.target.set(0,0,0)
  camera.position.set(0,.03,distance)
  camera.lookAt(0,0,0)
  controls.current?.update()
 },[camera,reset,size.width,size.height])
 useFrame(({clock})=>{
  uniforms.effects.value=effects?1:0
  uniforms.time.value=clock.elapsedTime
  const t=clock.elapsedTime
  if(body.current)body.current.position.y=.03+(effects?Math.sin(t*.9)*.012:0)
  // Keep accessible controls in the dashboard tree across canvas remounts.
  if(pins&&body.current){
   body.current.updateWorldMatrix(true,false)
   camera.updateMatrixWorld()
   for(const key of keys){
    const el=markers.current[key]
    if(!el)continue
    projected.fromArray(positions[key]).applyMatrix4(body.current.matrixWorld).project(camera)
    const x=(1+projected.x)*size.width/2,y=(1-projected.y)*size.height/2
    el.style.transform='translate3d('+x+'px,'+y+'px,0) translate(-50%,-50%)'
    el.style.visibility=Math.abs(projected.z)<=1?'visible':'hidden'
   }
  }
  if(ring.current)ring.current.position.y=Math.sin(t*.62)*1.04
  if(platform.current)platform.current.rotation.y=effects?t*.24:0
 })
 return <>
  <OrbitControls ref={controls} enablePan enableZoom enableDamping={effects} autoRotate={auto} autoRotateSpeed={.72} onStart={onManual}
    minDistance={1.25} maxDistance={9} makeDefault/>
  <group ref={body} position={[0,.03,.065]}>
   <mesh geometry={geometry}><shaderMaterial uniforms={uniforms} vertexShader={vertex} fragmentShader={fragment} transparent/></mesh>
   <mesh geometry={geometry}><meshBasicMaterial wireframe color="#22baff" transparent opacity={.105} depthWrite={false} blending={T.AdditiveBlending}/></mesh>
   {pins&&effects&&<lineSegments renderOrder={2}>
    <bufferGeometry><bufferAttribute attach="attributes-position" args={[links,3]}/></bufferGeometry>
    <shaderMaterial uniforms={uniforms} vertexShader={linkVertex} fragmentShader={linkFragment}
     transparent depthTest={false} depthWrite={false}/>
   </lineSegments>}
   {effects&&<mesh ref={ring} rotation={[-Math.PI/2,0,0]}>
   <ringGeometry args={[.68,.689,96]}/><meshBasicMaterial color="#58daff" transparent opacity={.64} side={T.DoubleSide}/>
   </mesh>}
  </group>
  <group ref={platform}>
   {[0,Math.PI].map(angle=><mesh key={angle} position={[0,-1.005,0]} rotation={[-Math.PI/2,0,angle]}>
    <ringGeometry args={[.695,.717,48,1,0,1.3]}/><meshBasicMaterial color={angle?'#ba94ff':'#5bffef'} side={T.DoubleSide}/>
   </mesh>)}
  </group>
  {[.44,.56,.61,.8,.824].map((radius,i)=><mesh key={radius} position={[0,-1.01,0]} rotation={[-Math.PI/2,0,0]}>
   <ringGeometry args={[radius,radius+(i===1?.018:.005),120]}/>
   <meshBasicMaterial color={i%2?'#9a6fff':'#30deff'} transparent opacity={.68} side={T.DoubleSide}/>
  </mesh>)}
 </>
}
export default function Human(props:SceneProps){
 const markers=useRef<Partial<Record<Channel,HTMLButtonElement>>>({})
 return <><Canvas frameloop="never" dpr={[1,1.5]} gl={{antialias:true,alpha:true}} camera={{fov:38,position:[0,0,3.42]}}>
  <Clock fps={props.effects?30:15} onFail={props.onFail}/>
  <Body {...props} markers={markers}/>
 </Canvas>
 {props.pins&&keys.map(key=><button key={key} type="button" title={channels[key].name}
   ref={el=>{markers.current[key]=el??undefined}} aria-label={'Inspect '+channels[key].name}
   className={'spot '+(key===props.selected?'chosen':'')} style={{color:channels[key].color}}
   onClick={()=>props.onSelect(key)}/>)}</>
}
