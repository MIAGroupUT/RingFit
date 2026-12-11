// Exercise a patient HTML with at least two reviewable visits, using the offline viewer.
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');

async function grid(frame){
  return frame.locator('#data').evaluate(async node=>{
    const bytes=Uint8Array.fromBase64?Uint8Array.fromBase64(node.textContent):
      Uint8Array.from(atob(node.textContent),c=>c.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    const data=await new Response(stream).json();
    return {spacing:data.spacing,size:data.size,offset:data.offset,
      anchor:data.bifurcation??data.lines[0][0]??data.center};
  });
}

async function checkLinkedSlices(from,to,fromGrid,toGrid,view,axis){
  await from.locator('[data-review='+view+']').click();
  await to.locator('[data-review='+view+'][aria-pressed=true]').waitFor();
  const classic=view==='classic';
  const slider=from.locator(classic?'#depth':'#review-depth');
  const output=to.locator(classic?'#position':'#review-position');
  const mapped=index=>Math.round((index*fromGrid.spacing[axis]-fromGrid.anchor[axis]+toGrid.anchor[axis])/toGrid.spacing[axis]);
  const steps=Math.floor(toGrid.spacing[axis]/fromGrid.spacing[axis])+1;
  const candidates=Array.from({length:fromGrid.size[axis]},(_,i)=>i)
    .filter(i=>mapped(i)>=0&&mapped(i+steps)<toGrid.size[axis]&&i+steps<fromGrid.size[axis]);
  const source=candidates[Math.floor(candidates.length/2)];
  assert(Number.isInteger(source),'Expected both crops to share slices in '+view);
  const waitForSlice=index=>{
    const text=classic?'^'+(index+1)+' /':'^Slice '+(toGrid.offset[axis]+index+1)+' /';
    return output.filter({hasText:new RegExp(text)}).waitFor();
  };
  await slider.evaluate((input,index)=>{
    input.value=index;
    input.dispatchEvent(new Event('input'));
  },source);
  await waitForSlice(mapped(source));
  await from.locator(classic?'#slice':'#review-overlay').evaluate((canvas,steps)=>{
    for(let i=0;i<steps;i++)canvas.dispatchEvent(new WheelEvent('wheel',{deltaY:-100,cancelable:true}));
  },steps);
  assert.equal(Number(await slider.inputValue()),source+steps);
  await waitForSlice(mapped(source+steps));
}

async function check(){
  assert(process.argv[2],'Pass a patient HTML exported by server.py.');
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,
    args:['--disable-gpu','--no-sandbox','--disable-dev-shm-usage']});
  try{
    const page=await browser.newPage({viewport:{width:1460,height:950},offline:true});
    page.setDefaultTimeout(90000);
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.goto(pathToFileURL(resolve(process.argv[2])).href,{waitUntil:'domcontentloaded'});
    const meta=await page.locator('#patient-report').evaluate(node=>JSON.parse(node.textContent));
    const ready=meta.visits.filter(visit=>visit.key);
    assert(ready.length>=2,'Choose a report with two or more reviewable visits.');
    assert.equal(await page.locator('#timeline button').count(),meta.visits.length);
    const visitFrame=name=>page.frame({name})??page.waitForEvent('framenavigated',frame=>frame.name()===name);
    const [left,right]=await Promise.all([visitFrame('stent-visit-reference'),visitFrame('stent-visit-visit')]);
    await left.locator('#wall-caption').waitFor();
    await right.locator('#wall-caption').waitFor();
    assert.equal(await left.locator('#name').textContent(),ready[0].scan);
    assert.equal(await right.locator('#name').textContent(),ready.at(-1).scan);

    await left.locator('[data-review=center]').click();
    await right.locator('[data-review=center][aria-pressed=true]').waitFor();
    await left.locator('#review-branch').selectOption('left');
    await left.locator('#review-depth').evaluate(slider=>{
      slider.value=20;
      slider.dispatchEvent(new Event('input'));
    });
    assert.equal(await left.locator('#review-depth').inputValue(),'20');
    await right.locator('#review-branch option[value=left]:checked').waitFor({state:'attached'});
    await right.locator('#review-position').filter({hasText:/^20\.0 /}).waitFor();
    const position=await right.locator('#review-position').textContent();
    assert.match(position,/^20\.0 /);
    assert.equal(await right.locator('#review-raw').isVisible(),false);
    const [snapshot]=await Promise.all([page.waitForEvent('download'),right.locator('#snapshot').click()]);
    assert.equal(await snapshot.failure(),null);
    assert.match(snapshot.suggestedFilename(),/_center\.png$/);
    await page.getByLabel('Show raw CT too').check();
    await right.locator('#review-raw').waitFor();

    const [leftGrid,rightGrid]=await Promise.all([grid(left),grid(right)]);
    await checkLinkedSlices(left,right,leftGrid,rightGrid,'axial',2);
    await checkLinkedSlices(right,left,rightGrid,leftGrid,'coronal',1);
    await checkLinkedSlices(left,right,leftGrid,rightGrid,'sagittal',0);
    await checkLinkedSlices(right,left,rightGrid,leftGrid,'classic',2);
    await left.locator('[data-review=center]').click();
    await right.locator('[data-review=center][aria-pressed=true]').waitFor();

    await page.getByLabel('Link views').uncheck();
    await right.locator('[data-review=axial]').click();
    await right.locator('[data-review=axial][aria-pressed=true]').waitFor();
    assert.equal(await left.locator('[data-review=center]').getAttribute('aria-pressed'),'true');
    await page.getByRole('button',{name:'Single visit',exact:true}).click();
    assert.equal(await page.locator('iframe').count(),1);
    if(meta.visits[0].key){
      const [first]=await Promise.all([
        page.waitForEvent('framenavigated',frame=>frame.name()==='stent-visit-visit'&&frame!==right),
        page.locator('#timeline button').first().click(),
      ]);
      await first.locator('#loading').waitFor({state:'hidden'});
      assert.equal(await first.locator('#name').textContent(),meta.visits[0].scan);
    }else{
      await page.locator('#timeline button').first().click();
      assert.match(await page.locator('#visit-notice').textContent(),/needed for review/);
    }

    await page.getByRole('button',{name:'Follow-up analysis'}).click();
    assert.equal(await page.locator('#measurements tr').count(),meta.visits.length);
    const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#csv').click()]);
    assert.equal(await download.failure(),null);
    assert.equal(download.suggestedFilename(),meta.patient+'__follow-up.csv');
    assert.equal(await page.locator('#download').isVisible(),false);
    assert.deepEqual(errors,[]);
  }finally{
    await browser.close();
  }
  console.log('Passed offline timeline, linked branch and native slice scrolling, analysis and CSV export.');
}
check().catch(error=>{console.error(error);process.exitCode=1});
