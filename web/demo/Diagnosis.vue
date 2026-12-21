<!-- 데이터셋을 열면 입력 상태, 근거, 변경 가능한 범위를 먼저 보여 준다. -->
<script setup>
import { computed } from 'vue'
import {
  Sparkles,
  ArrowRight,
  ChevronRight,
  Check,
  Undo2,
  FileText,
  History,
  ScanSearch,
  CircleCheck,
} from '@lucide/vue'
import { active, kind, id, view, state, jump, fmt, totals, trash, comparable, canUndo, undo, plan } from './store'
import SearchPurpose from './SearchPurpose.vue'
import { searchNext } from './diagnosis'
import { trainingReadiness } from './readiness'
import { questionPage, usable, conflictingAnswer, hasDocument } from './searchFlow'

const props = defineProps({ result: Object })
const next = computed(() =>
  kind.value === 'search' ? searchNext(active.value, props.result, plan.value) : props.result.next,
)
const suggestHelper = computed(
  () => kind.value === 'search' && /^(auto|queries|documents|data\/wrong)/.test(next.value.path),
)
const review = computed(() => view.value === 'review')
const pending = computed(() => props.result.issues.filter((c) => c.n))
const passed = computed(() => props.result.issues.filter((c) => !c.n))
const changes = computed(() => state.events.filter((e) => e.key === id.value && e.before && !e.undone))
const file = computed(() => state.events.find((e) => e.key === id.value && e.file))
const labels = computed(() => totals(active.value, 'label'))
const sample = computed(() => {
  const item = next.value
  if (!item.row) return ''
  const text = item.row.text
  if (!text) return item.row.query || item.row.answer || '본문 없음'
  if (item.path.startsWith('documents/')) return item.evidence
  return text.slice(0, 100) + (text.length > 100 ? '…' : '')
})
const search = computed(() => trainingReadiness(active.value, plan.value))
const available = computed(() => {
  const rows = active.value
  if (kind.value === 'search') {
    const questions = rows.filter((row) => usable(row, 'evaluate')).length
    const evaluation = search.value.test.length
    const valid = search.value.training.filter((row) => usable(row, 'triples')).length
    const prepare = !rows.length
      ? 'imports'
      : rows.some((row) => !hasDocument(row) && row.query?.trim())
        ? 'data/no-answer'
        : questionPage.value
    const withNegatives = rows.some(conflictingAnswer) ? 'data/wrong' : 'negative'
    return [
      ['색인용 문서', fmt(rows.filter((row) => usable(row, 'index')).length) + '행', 'export/index'],
      [
        '평가용 파일',
        evaluation ? fmt(evaluation) + '행' : questions ? '평가 분리' : '질문 필요',
        evaluation ? 'export/evaluate' : questions ? 'splits' : prepare,
      ],
      [
        '학습용 파일',
        valid ? fmt(valid) + '행' : questions ? '조건 확인' : '질문·오답 필요',
        valid ? 'export/triples' : !questions ? prepare : search.value.training.length ? withNegatives : 'training',
      ],
    ]
  }
  if (kind.value === 'judge') {
    const judged = rows.filter(comparable)
    return [
      ['채점기와 비교', fmt(judged.length) + '건', 'validation'],
      ['실패 사례', fmt(rows.filter((x) => x.verdict === '실패').length) + '건', 'failures'],
      ['판정 결과', fmt(rows.filter((x) => x.verdict).length) + '건', 'export'],
    ]
  }
  return [
    ['지시만', fmt(rows.filter((row) => row.text?.trim()).length) + '건', 'export/prompts'],
    ['응답 있는 대화', fmt(rows.filter((r) => r.text?.trim() && r.answer?.trim()).length) + '건', 'export/sft'],
    ['선호 쌍', fmt(rows.filter((r) => r.rejected && r.answer?.trim()).length) + '쌍', 'pairs'],
  ]
})
const links = computed(
  () =>
    ({
      search: [
        ['data', '문서·질문 목록'],
        ['splits', '데이터 분할'],
        ['corpus', '문서 나누기'],
        ['map', '의미 지도'],
        ['queries', '질문 만들기'],
        ['negative', '오답 연결'],
      ],
      classify: [
        ['labels', '라벨 관리'],
        ['map', '의미 지도'],
        ['similar', '근접 중복'],
      ],
      chat: [
        ['checks', '대화 검사'],
        ['map', '의미 지도'],
        ['pairs', '선호 쌍 검토'],
      ],
      judge: [
        ['validation', '채점기 검증'],
        ['failures', '실패 분석'],
      ],
    })[kind.value],
)
const tools = computed(() => {
  const r = props.result.report
  const rows = [
    [
      'auto',
      '규칙으로 정리',
      ['search', 'classify'].includes(kind.value) ? '중복·공백 변경 전후 확인' : '공백 정리 전후 확인',
      r.auto + '건',
    ],
    [
      kind.value === 'search' ? 'queries' : 'suggestions',
      kind.value === 'search' ? '질문 만들기' : '에이전트 제안 검토',
      '예시 제안 확인 후 승인',
      r.ai.length + '건',
    ],
    [
      'manual',
      '직접 검토',
      kind.value === 'judge' ? '점수를 보기 전 사람 판정' : '한 건씩 판단하고 바로 저장',
      [r.conflicts.length ? r.conflicts.length + '묶음' : '', r.review.length + '건'].filter(Boolean).join(' · '),
    ],
  ]
  if (r.held) rows.push(['manual/held', '보류 항목', '나중에 보기로 남긴 항목', r.held + '건'])
  if (kind.value === 'search') {
    for (const c of props.result.issues.filter((c) => c.path.startsWith('documents/')))
      rows.push([c.path, c.title, c.impact, c.value])
    for (const c of props.result.issues.filter((c) => c.n && c.path.startsWith('data/')))
      rows.push([c.path, c.title, c.impact, c.value])
    rows.push([
      'negative',
      '오답 연결',
      '정답과 헷갈리는 문서 검토',
      active.value.filter((row) => usable(row, 'evaluate') && !row.negative?.trim()).length + '건',
    ])
  }
  if (kind.value === 'chat')
    rows.push([
      'pairs',
      '선호 쌍 검토',
      '두 응답 비교',
      active.value.filter((x) => x.rejected && !x.decision).length + '쌍',
    ])
  return rows
})
</script>
<template>
  <SearchPurpose v-if="kind === 'search'" />
  <section v-if="review" class="panel">
    <div class="inset line">
      <h2>수정 및 검토</h2>
      <button class="text" @click="jump('overview')">진단 결과<ChevronRight /></button>
    </div>
    <button class="entry full assistant-link" @click="jump('ai')">
      <Sparkles />
      <div class="grow">
        <b>TADA 에이전트로 전체 자동 처리</b
        ><small>사용 중인 {{ fmt(active.length) }}행을 검사하고 수정할 범위를 먼저 보여줍니다.</small>
      </div>
      <ChevronRight />
    </button>
    <button v-for="[path, title, hint, num] in tools" :key="path" class="entry full" @click="jump(path)">
      <div class="grow">
        <b>{{ title }}</b
        ><small>{{ hint }}</small>
      </div>
      <span>{{ num }}</span
      ><ChevronRight />
    </button>
  </section>
  <template v-else>
    <section class="panel finding">
      <div class="finding-main">
        <div class="finding-info">
          <ScanSearch />{{ next.n ? '먼저 확인할 문제' : '진단 결과' }}
          <span>{{ changes.length ? '변경 ' + changes.length + '회 반영' : '수정 전 · 원본 유지' }}</span>
        </div>
        <h2>
          {{ next.title }} <span>{{ next.value }}</span>
        </h2>
        <p>{{ next.impact }}</p>
        <div class="cluster">
          <button class="primary" v-if="suggestHelper" @click="jump('ai')"><Sparkles />TADA 에이전트로 한 번에 준비</button>
          <button :class="suggestHelper ? 'btn' : 'primary'" @click="jump(next.path)">
            {{ next.action }}<ArrowRight />
          </button>
          <button
            v-if="kind === 'search' && plan.purpose !== 'index' && (search.syntheticEval || next.path === 'splits')"
            class="btn"
            @click="jump('imports')"
          >
            실제 평가 질문 가져오기
          </button>
        </div>
      </div>
      <div v-if="next.row" class="finding-example">
        <div class="line">
          <b><FileText />{{ next.row.title || '원문 예시' }}</b>
          <button class="text" @click="jump('data/' + next.row.id)">#{{ next.row.id }} 열기<ChevronRight /></button>
        </div>
        <div class="excerpt">{{ sample }}</div>
        <small
          v-if="
            next.evidence &&
            !next.path.startsWith('documents/') &&
            next.evidence !== sample &&
            next.evidence !== next.row.title
          "
          >{{ next.evidence }}</small
        >
      </div>
      <div v-if="changes.length" class="finding-change" role="status">
        <Check /><span>{{ changes[0].text }}</span>
        <button v-if="changes[0].helper" class="text" @click="jump('ai/' + changes[0].id)">처리 결과</button>
        <button class="text" v-if="canUndo(changes[0])" @click="undo(changes[0])"><Undo2 />되돌리기</button>
      </div>
    </section>
    <div class="layout board">
      <div>
        <section v-if="!active.length" class="panel inset">
          <h2>휴지통 {{ trash.length }}건</h2>
          <button class="text" @click="jump('trash')">복원할 항목 선택<ChevronRight /></button>
        </section>
        <section class="panel quality" v-if="active.length && (pending.length || passed.length)">
          <div class="line board-head" v-if="pending.length">
            <h2>
              진단 결과 <span>{{ pending.length }}종 검토 필요</span>
            </h2>
            <span class="live"><CircleCheck />변경 시 자동 갱신</span>
          </div>
          <button v-for="c in pending" :key="c.path" class="check-line" @click="jump(c.path)">
            <span class="severity" :data-level="c.level">{{ c.level }}</span>
            <span class="check-name"
              ><b>{{ c.title }}</b
              ><small>{{ c.impact }}</small></span
            >
            <b>{{ c.value }}</b
            ><span class="fix-link">{{ c.action }}<ChevronRight /></span>
          </button>
          <details v-if="passed.length" class="passed">
            <summary>통과한 검사 {{ passed.length }}종</summary>
            <div v-for="c in passed" :key="c.path" class="line">
              <span>{{ c.title }}</span
              ><span>{{ c.value }}</span>
            </div>
          </details>
          <div v-if="pending.length > 1" class="check-foot">한 항목에서 여러 문제가 발견될 수 있습니다.</div>
        </section>
        <section class="panel quality" v-if="result.tasks.length">
          <div class="board-head">
            <h2>{{ kind === 'search' ? '검색 데이터 준비' : '대화 만들기' }}</h2>
            <small v-if="kind === 'search'">색인에는 질문이 필요 없고, 임베딩 학습에는 오답이 선택 사항입니다.</small>
          </div>
          <button v-for="c in result.tasks" :key="c.path" class="check-line" @click="jump(c.path)">
            <span class="severity" data-level="준비">선택</span>
            <span class="check-name"
              ><b>{{ c.title }}</b
              ><small>{{ c.impact }}</small></span
            >
            <b>{{ c.value }}</b
            ><span class="fix-link">{{ c.action }}<ChevronRight /></span>
          </button>
        </section>
      </div>
      <div class="board-side">
        <section class="panel" v-if="kind === 'classify'">
          <div class="line board-head">
            <h2>라벨 분포</h2>
            <button class="text" @click="jump('labels')">관리<ChevronRight /></button>
          </div>
          <div class="distribution">
            <button v-for="[label, n] in labels.slice(0, 7)" :key="label" class="bar" @click="jump('labels')">
              <span>{{ label }}</span
              ><i><i :style="{ width: (n / labels[0][1]) * 100 + '%', background: '#8066e8' }" /></i>{{ fmt(n) }}
            </button>
            <small v-if="labels.length > 1"
              >최다 · 최소 {{ (labels[0][1] / labels.at(-1)[1]).toFixed(1) }}배 차이</small
            >
          </div>
        </section>
        <section class="panel" v-else>
          <div class="board-head">
            <h2>
              {{ kind === 'judge' ? '판정과 검증' : kind === 'chat' ? '대화 구성' : '이번 계획에서 내보낼 데이터' }}
            </h2>
          </div>
          <button v-for="[label, n, path] in available" :key="label" class="side-row" @click="jump(path)">
            {{ label }}<b>{{ n }}</b
            ><ChevronRight />
          </button>
          <div class="usage" v-if="kind === 'search'">
            <button class="line" @click="jump('training')"><b>모델 학습 조건</b><ChevronRight /></button>
            <small>{{ search.blockers.join(' ') || '학습에 필요한 데이터 수 충족' }}</small>
          </div>
          <div class="usage" v-if="kind === 'judge'">
            <small
              >기존 판정과 독립 판정을 나눠 볼 수 있습니다. 점수를 참고하거나 채택한 건은 비교에서 제외합니다.</small
            >
          </div>
        </section>
        <section class="panel">
          <div class="board-head"><h2>관련 도구</h2></div>
          <div class="cluster board-tools">
            <button class="btn" v-for="[path, label] in links" :key="path" @click="jump(path)">{{ label }}</button>
          </div>
          <button class="side-row" @click="jump('trash')">
            휴지통<b>{{ trash.length }}건</b><ChevronRight />
          </button>
          <button class="side-row" v-if="file" @click="jump('history')">
            <History />최근 파일 다시 받기<ChevronRight />
          </button>
        </section>
      </div>
    </div>
  </template>
</template>
<style scoped>
.assistant-link {
  background: #f7f5ff;
  color: var(--purple);
}
.assistant-link b {
  color: inherit;
}
.assistant-link:hover {
  background: #f0edff;
}
.finding {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 18px 32px;
  padding: 24px 26px;
  align-items: center;
}
.finding:not(:has(.finding-example)) .finding-main {
  grid-column: 1/-1;
}
.finding-info,
.finding-change,
.finding-example b,
.live,
.fix-link {
  display: flex;
  align-items: center;
  gap: 6px;
}
.finding-info {
  flex-wrap: wrap;
  color: var(--purple);
  font-size: 14px;
  font-weight: 660;
}
.finding-info span {
  border-left: 1px solid #d8dbe6;
  padding-left: 10px;
  margin-left: 4px;
  font-size: 13px;
  color: #697186;
  font-weight: 500;
}
.finding-main h2 {
  font-size: 24px;
  margin-top: 10px;
}
.finding-main h2 span {
  color: var(--purple);
  white-space: nowrap;
}
.finding-main p {
  margin: 6px 0 16px;
}
.finding-example {
  background: #f7f8fc;
  border-radius: 11px;
  padding: 16px 19px;
  font-size: 14px;
  line-height: 1.55;
}
.finding-example .line {
  gap: 4px;
}
.finding-example b {
  font-size: 14px;
}
.finding-example b svg {
  color: var(--mid);
}
.excerpt {
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
  margin: 6px 0;
  color: #41495d;
}
.finding-example small {
  font-weight: 560;
  color: #6349bd;
  white-space: pre-wrap;
}
.finding-change {
  grid-column: 1/-1;
  flex-wrap: wrap;
  border-top: 1px solid var(--line);
  padding-top: 12px;
  color: #0d7867;
  font-size: 14px;
}
.finding-change button {
  margin-left: auto;
  color: var(--purple);
}
.quality + .quality,
.board-side .panel + .panel {
  margin-top: 18px;
}
.board-head {
  padding: 19px 21px 16px;
  gap: 7px;
}
.board h2 {
  font-size: 17px;
}
.board-head h2 span {
  color: var(--purple);
  font-weight: 580;
  font-size: 14px;
  margin-left: 6px;
  white-space: nowrap;
}
.live {
  font-size: 12px;
  color: var(--mid);
  gap: 4px;
}
.live svg {
  width: 15px;
  color: #13917f;
}
.check-line,
.side-row,
.usage,
.passed,
.check-foot {
  border-top: 1px solid #eceef5;
}
.check-line {
  width: 100%;
  padding: 16px 21px;
  display: grid;
  grid-template-columns: 42px minmax(0, 1fr) max-content 108px;
  gap: 12px;
  text-align: left;
  font-size: 15px;
  line-height: 1.4;
}
.check-line small {
  margin-top: 3px;
}
.check-line:hover,
.side-row:hover,
.bar:hover {
  background: #faf9ff;
}
.check-line:hover b,
.side-row:hover b,
.usage button:hover b {
  color: var(--purple);
}
.panel button:focus-visible {
  outline-offset: -3px;
}
.severity {
  background: #fff3df;
  color: #95520c;
  text-align: center;
  border-radius: 6px;
  font-size: 12px;
  padding: 4px 0;
  font-weight: 640;
}
.severity[data-level='우선'] {
  background: #fff0f1;
  color: #bc3f54;
}
.severity[data-level='준비'],
.severity[data-level='보류'] {
  background: #eff2f8;
  color: #4d5871;
}
.severity[data-level='예시'] {
  background: #f1eefe;
  color: #6948c7;
}
.fix-link {
  justify-content: flex-end;
  gap: 3px;
  color: #6446c7;
  font-size: 13px;
  font-weight: 590;
}
.fix-link svg,
.side-row svg,
.usage svg {
  width: 16px;
}
.passed {
  margin: 0;
  padding: 0 21px;
  color: var(--mid);
  font-size: 14px;
}
.passed summary {
  padding: 14px 0;
  margin: 0;
}
.passed .line {
  padding: 0 0 12px;
}
.check-foot {
  font-size: 13px;
  color: var(--mid);
  padding: 13px 21px;
  background: #fbfcfe;
}
.distribution,
.board-tools {
  padding: 0 21px 18px;
}
.board-tools {
  gap: 7px;
}
.board-tools .btn {
  font-size: 13px;
  min-height: 34px;
  padding: 0 10px;
}
.side-row,
.usage {
  padding: 13px 21px;
  font-size: 14px;
}
.side-row,
.usage button {
  width: 100%;
  justify-content: flex-start;
}
.side-row b,
.side-row svg:last-child,
.usage svg {
  margin-left: auto;
}
.side-row b + svg:last-child {
  margin-left: 0;
}
.side-row svg,
.usage svg {
  color: var(--mid);
}
.usage {
  background: #fbfcfe;
}
@media (min-width: 761px) and (max-width: 1199px), (max-width: 600px) {
  .check-line {
    grid-template-columns: 38px 1fr auto;
    align-items: start;
    gap: 3px 10px;
    padding: 14px 16px;
  }
  .check-name {
    grid-row: 1/3;
    grid-column: 2;
  }
  .check-line > b {
    text-align: right;
  }
  .fix-link {
    grid-column: 3;
  }
  .board-head {
    padding: 16px;
  }
}
@media (max-width: 760px) {
  .finding {
    gap: 14px;
    padding: 18px;
  }
  .finding-example {
    padding: 12px 15px;
  }
  .finding-main h2 {
    font-size: 21px;
  }
  .board {
    grid-template-columns: minmax(0, 1fr);
  }
}
@media (max-width: 600px) {
  .finding {
    grid-template-columns: minmax(0, 1fr);
  }
  .finding-main p {
    margin-bottom: 12px;
  }
  .finding-info {
    font-size: 13px;
  }
  .finding-info span {
    font-size: 12px;
  }
  .check-name small {
    font-size: 12px;
  }
  .live {
    display: none;
  }
  .check-line {
    font-size: 14px;
  }
}
@media (max-width: 390px) {
  .check-line {
    grid-template-columns: minmax(0, 1fr) auto;
  }
  .check-name {
    grid-column: 1;
  }
  .severity {
    display: none;
  }
}
</style>
