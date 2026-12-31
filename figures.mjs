// Static SVG output keeps the published figures readable without a chart library.
const palette = ['#087966','#b54c1d','#3059ad','#7442a2']
const x = step => 76 + 4.14 * step
const y = rate => 452 - 672 * rate
const text = (left,top,value,size = 17,color = '#35455a',attrs = '') =>
  `<text x="${left}" y="${top}" font-size="${size}" fill="${color}" ${attrs}>${value}</text>`
const line = (a,b,c,d,color,width = 1,attrs = '') =>
  `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${color}" stroke-width="${width}" ${attrs}/>`
const start = (title,desc,h) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="${h}" viewBox="0 0 1100 ${h}" role="img" aria-labelledby="title desc"><title id="title">${title}</title><desc id="desc">${desc}</desc><rect width="1100" height="${h}" fill="#fafbf9"/><g font-family="Arial, sans-serif">` +
  text(34,45,title,28,'#152c3d','font-weight="bold"') + text(34,78,desc,18)
const end = '</g></svg>\n'

export function drawFigures(runs, series, histogram) {
  let chart = start('Four runs reached 25% accuracy at very different times',
    'GSM8K validation  /  1,024 questions per pass  /  One sampled answer per question',544)
  for (const n of [0,10,20,30,40,50]) {
    chart += text(60,y(n/100)+6,n+'%',16,'#40536a','text-anchor="end"')
    chart += line(76,y(n/100),904,y(n/100),'#d7dfe4')
  }
  for (const step of [0,40,80,120,160,200]) {
    chart += text(x(step),482,step,16,'#40536a','text-anchor="middle"')
  }
  chart += text(490,518,'Rollout step',18,'#40536a','text-anchor="middle"')
  chart += line(76,y(.25),904,y(.25),'#60707f',1.5,'stroke-dasharray="5 5"')
  chart += text(925,y(.25)+6,'25% reference',16)
  for (const {seed,accuracy} of runs) {
    const color = palette[seed]
    const labelY = [112,224,184,148][seed]
    const rows = series.filter(r => r.seed === seed).sort((a,b) => a.step - b.step)
    const points = rows.map(r => x(r.step)+','+y(r.accuracy).toFixed(2)).join(' ')
    chart += `<polyline fill="none" stroke="${color}" stroke-width="3.3" stroke-linejoin="round" points="${points}"/>`
    for (const r of rows) {
      chart += `<circle cx="${x(r.step)}" cy="${y(r.accuracy)}" r="3.2" fill="${color}"/>`
    }
    chart += line(904,y(accuracy),931,labelY,color,1.6)
    chart += text(940,labelY+5,'Seed '+seed+'  '+(100*accuracy).toFixed(1)+'%',17,color,'font-weight="bold"')
  }
  let bars = start('How often did the same question receive a correct answer?',
    'Step 200  /  1,024 matched questions  /  Four runs',377)
  histogram.forEach((n,i) => {
    const top = 111 + 49*i
    const color = i === 0 ? '#536b84' : i === 4 ? '#087966' : '#7489b4'
    bars += text(35,top+21,i+' of 4 runs',18)
    bars += `<rect x="155" y="${top}" width="${n*2.2}" height="28" fill="${color}"/>`
    bars += text(172+n*2.2,top+21,n+'  ('+(100*n/1024).toFixed(2)+'%)',18,'#152c3d','font-weight="bold"')
  })
  return {'trajectories.svg':chart+end,'agreement.svg':bars+end}
}
