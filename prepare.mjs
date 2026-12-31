// Assemble a private working directory from a pinned upstream tree and our source.
import { execFileSync } from 'node:child_process'
import { cpSync, existsSync, mkdtempSync, readFileSync, renameSync, rmSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import { tmpdir } from 'node:os'

const root = fileURLToPath(new URL('.', import.meta.url))
const dest = join(root, 'workspace')
const revision = 'c2734a26308710949fe13226960a1e8cece94b7e'
const upstream = 'https://github.com/stanford-cs336/assignment5-alignment.git'
const overlay = join(root, 'training')
const git = (cwd, ...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
if (existsSync(dest)) throw Error('workspace already exists. Use a fresh clone to rebuild.')
const temp = mkdtempSync(join(tmpdir(), 'olmo-base-'))
const stage = mkdtempSync(join(root, '.prepare-'))
try {
  git(temp, 'init', '-q')
  git(temp, 'remote', 'add', 'origin', upstream)
  git(temp, 'fetch', '-q', '--depth=1', '--filter=blob:none', 'origin', revision)
  if (git(temp, 'rev-parse', 'FETCH_HEAD') !== revision) throw Error('Unexpected revision')
  git(temp, 'checkout', '-q', revision, '--', 'cs336_alignment', 'tests', 'scripts',
      'data/gsm8k', 'pyproject.toml', 'uv.lock', '.python-version', 'README.md')
  git(temp, 'apply', '--unidiff-zero', join(overlay, 'tests/adapters.patch'))
  for (const file of ['cs336_alignment','tests','scripts','data','pyproject.toml','uv.lock','.python-version','README.md']) {
    cpSync(join(temp, file), join(stage, file), { recursive: true })
  }
  const expected = JSON.parse(readFileSync(join(overlay, 'checksums.json'), 'utf8'))
  for (const [file, digest] of Object.entries(expected)) {
    if (file !== 'tests/adapters.py') {
      const source = file.replace(/^cs336_alignment\//, 'src/')
      cpSync(join(overlay, source), join(stage, file), { force: false, errorOnExist: true })
    }
    const actual = createHash('sha256').update(readFileSync(join(stage, file))).digest('hex')
    if (actual !== digest) throw Error('Source mismatch in ' + file)
  }
  renameSync(stage, dest)
  console.log('Verified ' + Object.keys(expected).length + ' source files in workspace/')
} finally {
  rmSync(temp, { recursive: true, force: true })
  rmSync(stage, { recursive: true, force: true })
}
