// Run with Node.js 18 or later. The input files contain unquoted CSV fields.
import { readFileSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { drawFigures } from './figures.mjs'

function readTable(name) {
  const [header, ...rows] = readFileSync(new URL(name, import.meta.url), 'utf8').trim().split(/\r?\n/)
  const keys = header.split(',')
  return rows.map(line => {
    const fields = line.split(',')
    assert.equal(fields.length, keys.length, name)
    return Object.fromEntries(keys.map((key, i) => {
      if (key === 'hardware') return [key, fields[i]]
      assert(fields[i].trim() && Number.isFinite(Number(fields[i])), name)
      return [key, Number(fields[i])]
    }))
  })
}

const runs = readTable('runs.csv').sort((a,b) => a.seed - b.seed)
const series = readTable('validation.csv')
const patterns = readTable('patterns.csv')
const sum = a => a.reduce((s,x) => s + x, 0)
const mean = a => sum(a) / a.length
const pct = n => (100 * n).toFixed(2)
assert.deepEqual(runs.map(r => r.seed), [0,1,2,3])
assert.equal(series.length, 84)
const n = runs[0].questions
assert.equal(n, 1024)

const histogram = Array(5).fill(0)
const accepted = Array(4).fill(0)
const seen = new Set()
for (const row of patterns) {
  const mask = runs.map(r => row['seed_' + r.seed])
  assert(mask.every(v => v === 0 || v === 1))
  assert(Number.isInteger(row.questions) && row.questions >= 0)
  seen.add(mask.join(''))
  histogram[sum(mask)] += row.questions
  mask.forEach((hit,i) => { accepted[i] += hit * row.questions })
}
assert.equal(seen.size, 16)
assert.equal(patterns.length, 16)
assert.equal(sum(histogram), n)
assert.deepEqual(readTable('agreement.csv'), histogram.map((questions,runs_correct) => ({runs_correct,questions})))

let formatted = 0
for (const run of runs) {
  const points = series.filter(p => p.seed === run.seed).sort((a,b) => a.step - b.step)
  assert.equal(points.length, 21)
  assert.equal(run.questions, n)
  points.forEach((p,i) => {
    assert.equal(p.step, i * 10)
    assert.equal(p.accuracy * n, p.correct)
    assert(p.accuracy >= 0 && p.accuracy <= p.format_rate && p.format_rate <= 1)
  })
  const last = points.at(-1)
  formatted += last.format_rate * n
  assert.equal(last.correct, accepted[run.seed])
  assert.equal(last.correct, run.correct)
  assert.equal(last.accuracy, run.accuracy)
  assert.equal(points.find(p => p.accuracy >= .25)?.step, run.first_observed_step_at_25_percent)
  console.log('Seed', run.seed, '| step 40', points[4].correct, '| step 200', last.correct, '|', pct(last.accuracy) + '%')
}

const avg = mean(runs.map(r => r.accuracy))
const sd = Math.sqrt(sum(runs.map(r => (r.accuracy - avg) ** 2)) / (runs.length - 1))
assert.equal(sum(accepted), sum(histogram.map((v,i) => i * v)))
console.log('Mean', pct(avg) + '% | sample SD', pct(sd), 'percentage points')
console.log('Questions correct in 0 to 4 runs', histogram)
console.log('Correct in all four', pct(histogram[4] / n) + '%')
console.log('Mixed outcomes', sum(histogram.slice(1,4)))
console.log('Accepted', sum(accepted), '| formatted but rejected', formatted - sum(accepted), '| malformed', n * runs.length - formatted)
console.log('Host seconds', sum(runs.map(r => r.seconds)))

for (const [file, svg] of Object.entries(drawFigures(runs, series, histogram))) {
  const path = new URL(file, import.meta.url)
  if (process.argv.includes('--write')) writeFileSync(path, svg)
  else assert.equal(readFileSync(path, 'utf8'), svg, file + ' is stale')
}
console.log('All aggregate checks passed.')
