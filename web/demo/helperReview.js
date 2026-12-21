// 데모 에이전트. 진단에 사용한 공개 예시 정답과 규칙만 이용한다. 원본과 사람이 결정한 행은 수정하지 않는다.
import examples from '../../src/tada/modules/classification/example_data/topics.answers.json'
import drafts from '../../scripts/examples/content/gen_sft/sft.jsonl?raw'
import { corrections } from './data'
import { chatIssue, clean } from './store'

const allowed = (row) =>
  !row.decision && !row.skipAI && !row.distinct && !row.flipped && !row.origin?.startsWith('사람')
const demo = (row, values) => ({ ...row, ...values, origin: 'TADA 에이전트 · 예시' })
const blocked = (note) => ({ changes: [], note })
const step = (key, title, description, path, run) => ({ key, title, description, path, run })

// scripts/examples/build.py의 분명한 충돌만 첫 라벨이 원고의 라벨이다. 애매한 쌍에는 정답이 없다.
const labels = new Map(examples.details.conflicts.filter((x) => x.kind === '분명').map((x) => [x.text, x.labels]))
const shorts = new Map(examples.details.short.map((x) => [x.text, x.label]))
function conflicts(rows, { code, settings, report }) {
  const groups = report.conflicts
  if (groups.length && (!settings.llm || !settings.judge))
    return blocked('라벨 판정에 필요한 에이전트 또는 판정 모델이 꺼져 있습니다.')
  const changes = []
  let resolved = 0
  for (const group of groups) {
    const pair = code === 'classify' && labels.get(group[0].text)
    if (!pair || !group.every((row) => allowed(row) && pair.includes(row.label))) continue
    for (const row of group) if (row.label !== pair[0]) changes.push(demo(row, { label: pair[0] }))
    resolved++
  }
  const left = groups.length - resolved
  return { changes, note: left ? '정답이 불분명하거나 기존 결정이 있는 ' + left + '묶음은 직접 확인하세요.' : '' }
}
function relabel(rows, { settings, report }) {
  const suspects = report.ai.filter((row) => allowed(row) && corrections.has(row.text))
  if (suspects.length && (!settings.embed || !settings.judge || !settings.llm))
    return blocked('뜻 분석과 판정 모델, 에이전트를 켜야 라벨을 비교할 수 있습니다.')
  const changes = suspects.map((row) => demo(row, { label: corrections.get(row.text) }))
  return {
    changes,
    samples: suspects.slice(0, 3).map((row) => '#' + row.id + ' · ' + row.label + ' → ' + corrections.get(row.text)),
  }
}
function shortRows(rows, { code, settings, report }) {
  const pending = report.review.filter(allowed)
  if (pending.length && !settings.llm) return blocked('짧은 문장 검토 에이전트가 꺼져 있습니다.')
  const changes = pending
    .filter((row) => code === 'classify' && shorts.get(row.text) === row.label)
    .map((row) => demo(row, { decision: '유지' }))
  const left = pending.length - changes.length
  return { changes, note: left ? '라벨의 근거가 부족한 ' + left + '건은 직접 검토하세요.' : '' }
}
function nearCopies(rows, { settings, report }) {
  if (report.similar.length && !settings.embed) return blocked('뜻 분석이 꺼져 있습니다.')
  const changes = []
  for (const [original, copy] of report.similar) {
    // 데모의 제시 순서는 a 원문, b 쉼표 또는 어미만 바꾼 사본이다.
    if (!allowed(original) || !allowed(copy)) continue
    changes.push(demo(copy, { trash: true }))
  }
  return { changes, samples: changes.slice(0, 3).map((row) => '#' + row.id + ' · 사본을 휴지통으로 이동') }
}
export function classifySteps() {
  return [
    step(
      'conflicts',
      '라벨 충돌',
      '예시 원고에 정답이 명시된 묶음만 같은 라벨로 통일합니다.',
      'manual/conflicts',
      conflicts,
    ),
    step('relabel', '오라벨 수정', '예시 정답과 다른 라벨을 바로잡습니다.', 'suggestions', relabel),
    step(
      'short',
      '짧은 문장',
      '예시 원고에 주제와 함께 등록된 짧은 단어는 유지로 처리합니다.',
      'manual/short',
      shortRows,
    ),
    step('similar', '근접 중복', '예시의 원문은 남기고 확인된 사본만 휴지통으로 옮깁니다.', 'similar', nearCopies),
  ]
}

export const maskContact = (text) => text.replace(/[^\s@]+@[^\s@]+\.\w+|01[016789][- ]?\d{3,4}[- ]?\d{4}/g, '[가림]')
function maskMessages(messages) {
  return messages?.map((m) => {
    const next = { ...m }
    for (const key of ['content', 'value']) if (typeof m[key] === 'string') next[key] = maskContact(m[key])
    return next
  })
}
function contacts(rows) {
  const changes = []
  for (const row of rows.filter(allowed)) {
    const values = {}
    for (const key of ['text', 'answer', 'rejected']) {
      if (row[key] && maskContact(row[key]) !== row[key]) values[key] = maskContact(row[key])
    }
    const messages = maskMessages(row.messages)
    if (messages?.some((m, i) => m.content !== row.messages[i].content || m.value !== row.messages[i].value))
      values.messages = messages
    if (Object.keys(values).length) changes.push(demo(row, values))
  }
  return { changes, samples: changes.slice(0, 3).map((row) => '#' + row.id + ' · 연락처 → [가림]') }
}

// 도구를 실행하지 않고 마지막 닫는 괄호 하나로 복구되는 객체만 고친다.
function fixCall(call) {
  const args = call.function?.arguments
  if (typeof args !== 'string' || !args.trim().startsWith('{')) return call
  try {
    const corrected = args + '}'
    JSON.parse(corrected)
    return { ...call, function: { ...call.function, arguments: corrected } }
  } catch {
    return call
  }
}
function structure(rows) {
  const changes = []
  let unresolved = 0
  for (const row of rows.filter(allowed)) {
    if (!row.text.trim()) {
      changes.push(demo(row, { trash: true }))
      continue
    }
    if (!row.messages) continue
    const messages = row.messages
      .filter((m, i) => !(m.role === 'user' && JSON.stringify(m) === JSON.stringify(row.messages[i - 1])))
      .map((m) => (m.tool_calls ? { ...m, tool_calls: m.tool_calls.map(fixCall) } : m))
    if (JSON.stringify(messages) !== JSON.stringify(row.messages)) changes.push(demo(row, { messages }))
    if (['도구 호출 형식', '대화 구조'].includes(chatIssue({ ...row, messages }))) unresolved++
  }
  return { changes, note: unresolved ? '구조를 확정할 수 없는 대화 ' + unresolved + '건은 직접 검토하세요.' : '' }
}

// 제안은 지시 전체가 일치하는 경우만 사용한다. 업로드한 지시에 무관한 상투 문구를 붙이지 않는다.
const sourceAnswers = new Map()
for (const line of drafts.trim().split('\n')) {
  const { messages } = JSON.parse(line)
  if (messages.length === 2 && messages[0].role === 'user')
    sourceAnswers.set(clean(messages[0].content), messages[1].content)
}
const promptExamples = new Map([
  ['다음 문장의 맞춤법을 고쳐 줘.\n어의없게도 택배가 않 왔어요.', '어이없게도 택배가 안 왔어요.'],
  [
    '정가 48,000원인 신발을 25% 할인하면 얼마인지 계산 과정을 보여 줘.',
    '48,000원의 25%는 12,000원입니다. 정가에서 빼면 36,000원입니다.',
  ],
  [
    'orders 테이블에서 2024년에 한 번이라도 주문한 고객 수를 세는 SQL을 써 줘. 칸은 customer_id와 ordered_at이야.',
    "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE ordered_at >= '2024-01-01' AND ordered_at < '2025-01-01'",
  ],
  [
    '다음 안내문을 자연스러운 한국어로 옮겨 줘. 답은 [가림]으로도 보내 줘.\nPlease keep your receipt until the refund is complete.',
    '환불이 완료될 때까지 영수증을 보관해 주세요.',
  ],
  [
    '다음 문장을 자연스러운 한국어로 옮겨 줘.\nYour order has been shipped today and will arrive within two days.',
    '주문하신 상품은 오늘 발송됐으며 이틀 안에 도착할 예정입니다.',
  ],
  [
    '비 오는 날 매장 입구에 붙일 미끄럼 주의 안내문을 정중한 말투로 짧게 써 줘.',
    '빗물로 바닥이 미끄러우니 천천히 걸어 주세요.',
  ],
  [
    '동네 빵집이 비 오는 날에도 손님을 모을 수 있는 아이디어를 다섯 개 알려 줘.',
    '따뜻한 차 세트, 우산 대여, 비 오는 날 한정 메뉴, 동네 무료 배달, 젖은 우산 보관대를 준비해 보세요.',
  ],
  [
    '고객센터 상담원이 통화를 마칠 때 쓸 수 있는 인사말을 세 가지 써 줘.',
    '1. 문의해 주셔서 감사합니다.\n2. 더 궁금한 점은 언제든 연락 주세요.\n3. 오늘도 좋은 하루 보내세요.',
  ],
  ['다음 문장을 더 정중하게 바꿔 줘.\n내일까지 자료 보내.', '내일까지 자료를 보내 주실 수 있을까요?'],
  [
    '파이썬으로 리스트에서 짝수만 골라 새 리스트로 돌려주는 함수를 써 줘.',
    'def evens(values):\n    return [n for n in values if n % 2 == 0]',
  ],
  [
    '다음 리뷰가 긍정인지 부정인지 답하고 이유를 한 문장으로 덧붙여 줘.\n포장은 꼼꼼했는데 상품 색이 사진과 달라서 아쉬웠어요.',
    '부정입니다. 포장은 좋았지만 실제 색상이 사진과 달라 아쉬웠다는 평가입니다.',
  ],
  [
    '한 상자에 사과가 12개씩 들어 있어. 일곱 상자를 사서 15개를 이웃에게 나눠 주면 몇 개가 남는지 풀이와 함께 알려 줘.',
    '12 × 7 = 84개이고, 15개를 나누면 84 − 15 = 69개가 남아요.',
  ],
  [
    "달라마켓 앱의 새 '장바구니 공유' 기능을 알리는 푸시 알림 문구를 40자 안팎으로 세 개 써 줘.",
    '1. 달라마켓 장바구니를 가족과 공유하고 이번 주 장보기를 함께 준비하세요.\n2. 친구들과 함께 고를 장보기 목록, 달라마켓 장바구니 공유로 보내 보세요.\n3. 필요한 물건을 일일이 적지 말고 달라마켓 장바구니를 바로 공유해 보세요.',
  ],
  [
    '재택근무 첫날 챙기면 좋은 것을 체크리스트로 만들어 줘.',
    '□ 인터넷 연결 확인\n□ 화상 회의 장비 점검\n□ 업무 일정 확인\n□ 팀 연락처 저장',
  ],
  [
    '다음 글을 한 문장으로 요약해 줘.\n달라마켓은 다음 달부터 오후 10시 전에 주문하면 다음 날 아침에 받는 새벽 배송을 수도권에서 시작한다. 처음 석 달은 배송비를 받지 않고, 그 뒤에는 회원 등급에 따라 배송비를 다르게 받는다.',
    '달라마켓은 다음 달부터 수도권에서 밤 10시 전 주문 건을 다음 날 아침에 배송하고 첫 석 달은 무료, 이후에는 회원 등급별 요금을 적용한다.',
  ],
  [
    '회사 송년회에서 할 만한 짧은 게임을 세 가지 추천해 줘.',
    '팀별 초성 퀴즈, 올해의 사진 맞히기, 30초 몸으로 말하기를 추천합니다.',
  ],
  [
    '다음 회의 내용을 할 일 목록으로 정리해 줘.\n포장 상자 크기를 두 가지로 줄이기로 했다. 박지수 님이 공급처 견적을 금요일까지 받아 오고, 이도윤 님은 새 상자에 맞는 완충재를 시험한다. 다음 회의는 다음 주 화요일이다.',
    '포장 상자 규격을 두 가지로 통일합니다.\n- 박지수 님은 금요일까지 공급처 견적을 받습니다.\n- 이도윤 님은 새 규격의 완충재를 시험합니다.\n- 다음 주 화요일에 결과를 논의합니다.',
  ],
  [
    '중고 물건을 사고팔 때 사기를 피하는 요령을 네 가지 알려 줘.',
    '판매 이력을 확인하고, 실물 사진을 요청하고, 공식 결제 수단을 이용하고, 거래 기록을 보관하세요.',
  ],
  [
    '자바스크립트에서 숫자 배열의 합을 구하는 방법을 짧은 예와 함께 알려 줘.',
    'reduce로 각 원소를 누적합니다. [1, 2, 3].reduce((sum, n) => sum + n, 0)의 결과는 6입니다.',
  ],
  [
    '적금과 예금의 차이를 초등학생도 알아듣게 설명해 줘.',
    '정기적금은 용돈을 매달 조금씩 모으고, 정기예금은 모아 둔 돈을 한 번에 맡겨요.',
  ],
  [
    '택배 송장 번호가 왜 필요한지 두세 문장으로 설명해 줘.',
    '택배마다 고유한 번호를 붙여 다른 짐과 구분합니다. 이 번호로 배송 위치도 확인할 수 있어요.',
  ],
  [
    '다음 고객 문의가 배송, 환불, 상품 문의 가운데 어디에 속하는지 하나만 골라 이유와 함께 답해 줘.\n주문한 지 일주일이 지났는데 아직 상품을 못 받았어요.',
    '배송 문의입니다. 주문한 상품이 아직 도착하지 않았기 때문입니다.',
  ],
  [
    '고객지원팀에 새로 들어온 김하늘 님을 환영하는 메일의 첫 문단을 따뜻한 말투로 써 줘.',
    '김하늘 님, 고객지원팀에 오신 것을 진심으로 환영합니다. 적응하는 동안 궁금한 점이 있다면 언제든 편하게 말씀해 주세요.',
  ],
  [
    '반품 처리가 늦어진 것을 사과하는 고객 답장을 세 문장으로 써 줘.',
    '반품 처리가 늦어져 죄송합니다. 진행 상황을 확인하겠습니다. 확인하는 대로 처리 일정을 안내해 드리겠습니다.',
  ],
])
export function demoReply(row, code) {
  const prompt = maskContact(clean(row.text))
  if (code === 'chat') return sourceAnswers.get(prompt)
  if (code === 'prompts') return promptExamples.get(prompt)
}
function responses(rows, { settings, code }) {
  const changes = []
  let left = 0
  for (const row of rows.filter(allowed)) {
    const issue = chatIssue(row)
    if (!['응답 없음', '짧은 응답', '긴 응답', '반복 루프'].includes(issue)) continue
    if (!settings.llm) return blocked('응답 에이전트가 꺼져 있습니다.')
    const answer = demoReply(row, code)
    if (!answer || row.answer === answer || row.messages?.length > 2) {
      left++
      continue
    }
    const values = { answer, synthetic: true }
    if (row.messages?.at(-1)?.role === 'assistant')
      values.messages = [...row.messages.slice(0, -1), { ...row.messages.at(-1), content: answer }]
    changes.push(demo(row, values))
  }
  return {
    changes,
    note: left ? '근거가 부족한 응답 ' + left + '건은 직접 검토하세요.' : '',
    samples: changes.slice(0, 3).map((x) => '#' + x.id + ' · ' + x.answer.slice(0, 50)),
  }
}
function preferences(rows) {
  const changes = []
  let left = 0
  for (const row of rows.filter(allowed)) {
    if (!row.rejected || !row.answer) continue
    const { score_chosen: a, score_rejected: b } = row.raw ?? {}
    if (!Number.isFinite(a) || !Number.isFinite(b) || a > b) continue
    if (a === b || row.answer === row.rejected) {
      left++
      continue
    }
    const values = { answer: row.rejected, rejected: row.answer, flipped: true }
    if (row.messages?.at(-1)?.role === 'assistant')
      values.messages = [...row.messages.slice(0, -1), { ...row.messages.at(-1), content: row.rejected }]
    changes.push(demo(row, values))
  }
  return { changes, note: left ? '동점 또는 동일한 답변 ' + left + '쌍은 우열을 정하지 않았습니다.' : '' }
}
export function chatSteps() {
  return [
    step(
      'contacts',
      '개인정보 가리기',
      '지시와 응답, 대화에 포함된 이메일과 휴대폰 번호를 가립니다.',
      'manual/chat',
      contacts,
    ),
    step(
      'structure',
      '대화 구조 정리',
      '빈 지시는 휴지통에 옮기고 연속된 동일 발화와 누락된 도구 인자 닫는 괄호를 정리합니다.',
      'manual/chat',
      structure,
    ),
    step(
      'responses',
      '응답 보완',
      '빈 응답과 짧거나 긴 응답, 반복 응답에 지시가 일치하는 예시 답변을 넣고 합성으로 표시합니다.',
      'manual/chat',
      responses,
    ),
    step(
      'preferences',
      '선호 쌍 정리',
      '점수가 더 높은 답이 비선호에 있으면 두 답을 맞바꿉니다.',
      'pairs',
      preferences,
    ),
  ]
}
