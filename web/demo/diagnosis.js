// 홈의 바로가기와 데이터셋의 첫 조치가 항상 같은 검사 결과를 가리킨다.
import { computed } from 'vue'
import { active, id, kind, report, analyze, chatIssue, clean, fmt, state } from './store'
import { hasDocument, hasQuery, hasNegative, conflictingAnswer } from './searchFlow'
import { trainingReadiness } from './readiness'
import { documentChecks } from './documentChecks'

const chatEffects = {
  개인정보: '연락처가 학습 데이터에 남음',
  '도구 호출 형식': '도구 인자를 읽을 수 없음',
  '빈 지시': '요청 내용이 없어 응답을 판단하기 어려움',
  '응답 없음': '응답 학습에서 제외',
  '선호 점수 역전': '낮은 점수의 답변을 선호로 학습',
  '대화 구조': '사용자와 모델의 발화 순서 확인',
  '짧은 응답': '응답이 충분한지 확인',
  '반복 루프': '같은 문자열 반복 학습',
  '긴 응답': '모델 입력 길이 초과 가능성',
}

export function diagnosis(rows, kind, code, report = analyze(rows, kind, code)) {
  const list = []
  function add(title, n, impact, path, action, row, evidence = '', level = '확인', unit = '건') {
    list.push({ title, n, value: fmt(n) + unit, impact, path, action, row, evidence, level: n ? level : '통과' })
  }
  const { duplicates, conflicts, spaces, leaks, ai, review, held, similar } = report
  if (kind === 'classify') {
    const pair = conflicts[0]
    add(
      '라벨 충돌',
      conflicts.length,
      '같은 문장을 서로 다른 라벨로 학습',
      'manual/conflicts',
      '라벨 비교',
      pair?.[0],
      pair?.map((x) => '#' + x.id + ' ' + x.label).join('  ↔  '),
      '우선',
      '묶음',
    )
  }
  if (kind === 'search') {
    const wrong = rows.filter(conflictingAnswer)
    if (rows.some(hasNegative))
      add(
        '정답과 같은 오답',
        wrong.length,
        '같은 글이 정답과 오답에 동시 등록',
        'data/wrong',
        '오답 수정',
        wrong[0],
        wrong[0]?.query,
        '우선',
      )
    const empty = rows.filter((x) => !hasDocument(x))
    add(
      '정답 문서 없음',
      empty.length,
      '질문에 해당하는 본문이 없어 학습과 평가에서 제외',
      'data/no-answer',
      '정답 입력',
      empty[0],
      empty[0]?.query,
      '우선',
    )
  }
  if (kind === 'judge') {
    const disputed = review.filter((x) => x.disputed).length
    add(
      '미판정 실행',
      review.length,
      '사람 판정 전에는 검증 표본에서 제외',
      'manual/pending',
      '실행 판정',
      review[0],
      disputed ? '미판정 중 평가자 불일치 ' + disputed + '건 포함' : '점수를 공개하기 전에 먼저 판정',
      '우선',
    )
  }
  const promptsOnly = kind === 'chat' && rows.length && (code === 'prompts' || !rows.some((row) => row.answer?.trim()))
  if (kind === 'chat') {
    const byIssue = new Map()
    for (const row of review) {
      const key = chatIssue(row)
      if (!byIssue.has(key)) byIssue.set(key, [])
      byIssue.get(key).push(row)
    }
    for (const key of Object.keys(chatEffects)) {
      const items = byIssue.get(key)
      if ((!items && key !== '응답 없음') || (key === '응답 없음' && promptsOnly)) continue
      const path =
        key === '응답 없음' && ai.length && ai.length === items?.length && state.settings.llm
          ? 'suggestions'
          : 'manual/issue-' + encodeURIComponent(key)
      add(
        key,
        items?.length || 0,
        chatEffects[key],
        path,
        path === 'suggestions' ? '응답 제안' : '대화 검토',
        items?.[0],
        items?.[0]?.answer ? '응답  ' + items[0].answer.slice(0, 76) : '',
        ['개인정보', '도구 호출 형식'].includes(key) ? '우선' : '확인',
      )
    }
  }
  if (kind === 'classify' || kind === 'search') {
    const first = duplicates[0]
    const original = first && rows.find((r) => clean(r.text) === clean(first.text))
    add(
      kind === 'search' ? '중복 문서' : '중복 문장',
      duplicates.length,
      kind === 'search' ? '같은 내용이 검색 결과에 반복 노출' : '같은 예시가 학습에 반복 사용됨',
      'auto/duplicates',
      '중복 비교',
      first,
      first && '#' + original.id + ' 유지 · #' + first.id + ' 휴지통 이동 후보',
    )
  }
  if (kind === 'search') {
    for (const check of documentChecks(rows)) {
      add(
        check.title,
        check.items.length,
        check.impact,
        'documents/' + check.key,
        check.action,
        check.items[0]?.row,
        check.sample,
      )
    }
  }
  add('불필요한 공백', spaces.length, '같은 글의 표기 불일치', 'auto/spaces', '전후 비교', spaces[0])
  if (kind === 'classify' || kind === 'search') {
    add(
      '분할 간 중복',
      leaks.length,
      kind === 'search'
        ? '같은 질문이나 정답 문서가 여러 분할에 포함됩니다.'
        : '학습과 평가에 같은 글이 들어갈 수 있음',
      'splits',
      '분할 확인',
      leaks[0]?.[0],
      leaks[0]?.map((x) => '#' + x.id + ' ' + x.split).join(' · '),
      '확인',
      '묶음',
    )
  }
  if (kind === 'classify') {
    add('짧은 문장', review.length, '문맥이 부족해 라벨 판단이 어려움', 'manual/short', '문장 검토', review[0])
    if (code === 'classify') {
      add('오라벨 의심', ai.length, '예시 정답과 라벨이 다름', 'suggestions', '제안 검토', ai[0], ai[0]?.label, '예시')
      add(
        '근접 중복',
        similar.length,
        '표현만 다른 문장일 수 있음',
        'similar',
        '두 문장 비교',
        similar[0]?.[0],
        similar[0]?.[1].text,
        '예시',
        '쌍',
      )
    }
  }
  if (held)
    add(
      '보류',
      held,
      '이번 검토에서 결정을 미룸',
      'manual/held',
      '다시 검토',
      rows.find((r) => r.decision === '보류'),
      '',
      '보류',
    )
  const checks = list.length
  if (kind === 'search') {
    const canSuggest = ai.length && state.settings.llm
    const missing = rows.filter((x) => hasDocument(x) && !hasQuery(x))
    const waiting = review.filter(hasDocument)
    if (waiting.length)
      add(
        '오답 미연결',
        waiting.length,
        '오답을 포함한 학습용 파일에 필요',
        'negative',
        '오답 연결',
        waiting[0],
        waiting[0].query,
        '준비',
      )
    if (missing.length)
      add(
        '질문 없는 문서',
        missing.length,
        '질문과 정답을 묶어 학습·평가할 때 필요',
        canSuggest ? 'queries' : 'data/no-query',
        canSuggest ? '질문 만들기' : '직접 입력',
        missing[0],
        missing[0].title,
        '준비',
      )
  }
  if (promptsOnly && review.length) {
    const waiting = review.filter((row) => chatIssue(row) === '응답 없음')
    const assist = state.settings.llm && waiting.length === ai.length
    if (waiting.length)
      add(
        '응답 만들기',
        waiting.length,
        '응답을 포함한 대화 파일이 필요할 때만 작성',
        assist ? 'suggestions' : 'manual/issue-' + encodeURIComponent('응답 없음'),
        assist ? '응답 제안' : '직접 작성',
        waiting[0],
        '',
        '준비',
      )
  }
  const issues = list.slice(0, checks)
  const tasks = list.slice(checks)
  const first = issues.find((c) => c.n)
  const fallback = rows.length
    ? {
        title: '남은 검토 항목 없음',
        path: promptsOnly ? 'export/prompts' : kind === 'search' && tasks.length ? 'export/index' : 'export',
        action: promptsOnly ? '지시 내보내기' : kind === 'search' && tasks.length ? '색인용 문서 내보내기' : '내보내기',
        impact: promptsOnly
          ? '지시 모음은 응답이 없어도 내보낼 수 있습니다.'
          : kind === 'search' && tasks.length
            ? '색인용 문서는 바로 내보낼 수 있습니다. 학습·평가용 데이터는 별도로 준비할 수 있습니다.'
            : '파일에 포함될 대상과 형식 확인',
        level: '완료',
      }
    : {
        title: '사용 중인 데이터 없음',
        path: 'imports',
        action: '데이터 추가',
        impact: '파일을 가져오거나 휴지통에서 복원',
        level: '준비',
      }
  return { issues, tasks, next: first || fallback, report }
}

export const currentDiagnosis = computed(() => diagnosis(active.value, kind.value, id.value, report.value))

// 데이터셋 목록과 진단에서 같은 목표와 다음 행동을 보여 준다.
export function searchNext(rows, result, plan = {}) {
  const goal = plan.purpose || 'train'
  const { issues, tasks, next } = result
  if (!rows.length) return next
  const action = (title, impact, path, action) => ({ title, impact, path, action })
  const info = trainingReadiness(rows, plan)
  const issue = issues.find((i) => i.n && (goal !== 'index' || /^(auto|documents)\//.test(i.path)))
  if (issue && issue.path !== 'splits') return issue
  if (goal === 'index') {
    return info.documents
      ? action(
          '색인용 문서가 준비됐습니다',
          '질문이나 오답 없이 문서만 내보낼 수 있습니다.',
          'export/index',
          '색인용 문서 내보내기',
        )
      : action('검색할 문서가 없습니다', '본문이 있는 파일을 가져오세요.', 'imports', '문서 가져오기')
  }
  if (!info.questions) return tasks.find((t) => ['queries', 'data/no-query'].includes(t.path)) || next
  if (issue || info.leaks.length)
    return issue || action('겹치는 질문과 정답을 확인하세요', info.blockers.join(' '), 'splits', '분할 확인')
  if (goal === 'train' && info.questions < 21)
    return action(
      '질문과 정답을 더 준비하세요',
      '최소 학습 20건과 평가 1건이 필요합니다. 현재 ' + info.questions + '건입니다.',
      result.report.ai.length ? 'ai' : 'imports',
      result.report.ai.length ? 'TADA 에이전트로 준비' : '데이터 추가',
    )
  if (!info.test.length)
    return action(
      '평가에 쓸 질문을 따로 남겨 주세요',
      '학습에 사용하지 않은 질문으로 검색 성능을 확인합니다. 기존 질문을 나누거나 실제 검색 기록을 추가할 수 있습니다.',
      plan.roles ? 'training' : 'splits',
      plan.roles ? '분할 용도 확인' : '추천 분할 미리보기',
    )
  const warning = info.syntheticEval ? ' 평가에 쓰는 질문이 모두 AI 예시입니다. 실제 검색 기록으로도 확인하세요.' : ''
  if (goal === 'evaluate')
    return action(
      '평가 파일을 준비할 수 있습니다',
      '평가 질문 ' + fmt(info.test.length) + '행과 검색 대상 문서 전체를 함께 내보냅니다.' + warning,
      'export/evaluate',
      '평가 파일 확인',
    )
  if (info.blockers.length)
    return action('학습 조건을 확인하세요', info.blockers.join(' '), 'training', '학습 계획 확인')
  return action(
    '학습에 필요한 수량을 갖췄습니다',
    '학습 ' +
      fmt(info.training.length) +
      '건 · 검증 ' +
      fmt(info.validation.length) +
      '건 · 평가 ' +
      fmt(info.test.length) +
      '건.' +
      warning,
    'training',
    '학습 계획 확인',
  )
}
