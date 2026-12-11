// Review an exported case offline, comparing the axial display against the
// packed CT and Step 05 arrays independently of the viewer's sampling helpers.
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
async function check(){
  if(!process.argv[2])throw Error('Pass the path to an exported case HTML.');
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,
    args:['--disable-gpu','--no-sandbox','--disable-dev-shm-usage']});
  try{
    const page=await browser.newPage({viewport:{width:1400,height:900}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL(resolve(process.argv[2])).href);
    await page.waitForSelector('#wall-caption:text("registered mesh")',{timeout:90000});
    const frames=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
    const arc=await page.inputValue('#review-depth');
    const raw=await page.locator('#wall-raw').evaluate(c=>c.toDataURL());
    await page.selectOption('#review-source','mask');await frames();
    assert.equal(await page.inputValue('#review-depth'),arc);
    assert.equal(await page.locator('#wall-raw').evaluate(c=>c.toDataURL()),raw);
    const detailHeight=await page.locator('#wall-raw').evaluate(c=>c.height);
    await page.selectOption('#review-span','full');await frames();
    const fullHeight=await page.locator('#wall-raw').evaluate(c=>c.height);
    assert(fullHeight>=Math.floor(Number(await page.locator('#review-depth').getAttribute('max'))));
    await page.selectOption('#review-span','section');await frames();
    assert.equal(await page.locator('#wall-raw').evaluate(c=>c.height),detailHeight);
    assert.equal(await page.inputValue('#review-depth'),arc);
    await page.click('[data-review=axial]');await frames();
    const count=await page.evaluate(async()=>{
      const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
      const stream=new Blob([bytes(document.getElementById('data').textContent)]).stream().pipeThrough(new DecompressionStream('gzip'));
      const d=await new Response(stream).json(),ct=new Int16Array(bytes(d.ct).buffer),mask=bytes(d.labels);
      const [w,h]=d.size,slice=Number(document.getElementById('review-depth').value),offset=w*h*slice;
      const window=document.getElementById('window').value.split(',').map(Number);
      const alpha=Number(document.getElementById('review-alpha').value)/100;
      for(const [id,overlay] of [['review-raw',false],['review-overlay',true]]){
        const render=document.getElementById(id),actual=render.getContext('2d').getImageData(0,0,render.width,render.height).data;
        const small=document.createElement('canvas');small.width=w;small.height=h;
        const ctx=small.getContext('2d'),image=ctx.createImageData(w,h);
        for(let i=0;i<w*h;i++){
          const gray=Math.max(0,Math.min(255,255*(ct[offset+i]-window[0])/(window[1]-window[0])));
          const a=overlay&&mask[offset+i]===1?alpha:0;
          [77,224,221].forEach((c,j)=>image.data[4*i+j]=gray*(1-a)+c*a);
          image.data[4*i+3]=255;
        }
        ctx.putImageData(image,0,0);
        const check=document.createElement('canvas');check.width=render.width;check.height=render.height;
        const context=check.getContext('2d');context.drawImage(small,0,0,check.width,check.height);
        const expected=context.getImageData(0,0,check.width,check.height).data;
        for(let j=0;j<actual.length;j++)if(Math.abs(actual[j]-expected[j])>1)throw Error(id+' source pixel mismatch at '+j);
      }
      return w*h;
    });
    for(const mode of ['center','coronal','sagittal','classic']){
      await page.click('[data-review='+mode+']');await frames();
    }
    assert.deepEqual(errors,[]);
    console.log('Verified overlay switching, navigation, and '+count+' native axial CT and Step 05 samples.');
  }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1});
