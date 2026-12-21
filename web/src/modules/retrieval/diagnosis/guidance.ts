// 같은 진단 결과라도 작업 목적에 따라 먼저 할 일과 선택 사항이 달라진다.
// 목적은 화면에만 쓰며 데이터셋이나 학습 설정을 변경하지 않는다.
import type { HelperRunRead } from '@/system/types'
import type { CheckRead, DatasetRead, TrainingStateRead } from '@/modules/retrieval/types'

export const GOALS = {
  index: '내 문서에서 찾아보기',
  evaluation: '얼마나 잘 찾는지 확인',
  training: '검색 모델 개선',
} as const
export type Goal = keyof typeof GOALS

/** 가져온 형식과 현재 남은 질문·오답으로만 추천한다. 명시적으로 고른 목적은 그대로 둔다. */
export function recommendedGoal(data: Pick<DatasetRead, 'shape' | 'query_count' | 'negative_count'>): Goal {
  if (!data.query_count) return 'index'
  if (data.negative_count || data.shape === 'triplet' || data.shape === 'scored') return 'training'
  return 'evaluation'
}

export function savedGoal(value: string | null): Goal | null {
  return value && Object.hasOwn(GOALS, value) ? (value as Goal) : null
}

/** 요약과 다음 행동에서 같은 범위의 검사만 본다. 다른 검사도 직접 열 수 있다. */
export function relevantStage(goal: Goal, stage: number): boolean {
  return goal === 'training' || stage === 1 || (goal === 'evaluation' && stage === 2)
}

export interface NextStep {
  action: 'add' | 'review' | 'helper' | 'split' | 'train' | 'evaluate' | 'beir' | 'preview' | 'mine' | 'models'
  title: string
  button: string
  issue?: CheckRead
}

interface GuideInput {
  goal: Goal
  documents: number
  queries: number
  leaks: number
  checks: CheckRead[]
  training: TrainingStateRead | null
  helper?: HelperRunRead | null
  llm: boolean
  embedding: boolean
}

// 서버의 학습 최소 기준은 검증·평가를 뺀 실제 학습 질문에만 적용한다.
const MIN_TRAIN_QUERIES = 20

export function nextStep(input: GuideInput): NextStep {
  const { goal, documents, queries, leaks, checks, training, helper, llm, embedding } = input
  if (helper?.status === 'asking') {
    const title = helper.steps.find((step) => step.status === 'ask')?.title
    return { action: 'helper', title: `${title ?? '다음 작업'}에 대한 허락을 기다리고 있습니다.`, button: '요청 내용 확인' }
  }
  if (helper?.status === 'running') {
    const title = helper.steps.find((step) => step.status === 'running')?.title
    return {
      action: 'helper',
      title: helper.stop_requested ? '에이전트가 작업을 멈추고 있습니다.' : `${title ?? '에이전트 작업'} 진행 중입니다.`,
      button: '에이전트 진행 보기',
    }
  }
  if (training?.run?.status === 'running') {
    const title = training.run.steps?.find((step) => step.status === 'running')?.title
    return {
      action: 'train',
      title: training.run.stop_requested ? '학습을 멈추고 있습니다.' : `${title ?? '학습'} 진행 중입니다.`,
      button: '학습 진행 보기',
    }
  }
  if (!documents) return { action: 'add', title: '검색할 문서부터 가져오세요.', button: '문서 가져오기' }
  const open = checks.filter(
    (check) => relevantStage(goal, check.stage) && check.grade !== 'good' && (check.view_count || check.key === 'repeat'),
  )
  const review = (issue: CheckRead, title: string): NextStep => ({ action: 'review', button: '검토하기', issue, title })
  const documentIssue = open.find((c) => c.stage === 1 && c.grade === 'bad')
  if (goal === 'index') {
    if (documentIssue)
      return review(documentIssue, '원문에서 문제가 있는 부분을 확인하세요. 검색 시험도 가능합니다.')
    return {
      action: 'preview',
      title: embedding
        ? '평소 쓰는 질문을 입력하고 답을 뒷받침하는 원문을 열어보세요.'
        : '문서에 있는 단어나 문장을 입력해 원문에서 찾아보세요.',
      button: embedding ? '원문 검색 시험' : '본문 찾기',
    }
  }
  if (!queries) {
    if (documentIssue) return review(documentIssue, '질문을 만들기 전에 문서의 문제를 확인하세요.')
    if (llm && goal === 'training') {
      return { action: 'helper', title: '문서를 바탕으로 질문과 정답을 만들 수 있습니다.', button: 'TADA 에이전트 열기' }
    }
    return {
      action: 'add',
      title: '실제 질문과 정답 문서를 연결한 데이터를 가져오세요.',
      button: '질문과 정답 가져오기',
    }
  }

  const conflict = open.find((check) => check.key === 'conflict')
  if (conflict) return review(conflict, '같은 문서에 정답과 오답이 모두 기록됐습니다. 맞는 판정을 확정하세요.')
  const missing = open.find((check) => check.key === 'no_positive')
  if (missing) return review(missing, '정답이 없는 질문에 정답 문서를 지정하거나 해당 질문을 제외하세요.')
  if (leaks)
    return {
      action: 'split',
      title: '같은 묶음이 여러 분할에 들어 있어 평가 점수가 부풀 수 있습니다.',
      button: '분할 중복 확인',
    }
  const serious = open.find((check) => check.grade === 'bad')
  if (serious) return review(serious, '검색 결과에 영향을 줄 수 있는 문제부터 확인하세요.')
  const plan = training?.plan
  if (goal === 'training' && (plan?.documents ?? documents) < 2) {
    return { action: 'add', title: '정답과 비교할 수 있도록 문서가 최소 2개 필요합니다.', button: '문서 추가' }
  }
  if (plan && !plan.eval_queries) {
    return {
      action: 'split',
      title: '평가에만 쓸 질문을 따로 두세요. 정답이 있는 질문이 필요합니다.',
      button: '평가 질문 나누기',
    }
  }
  if (goal === 'evaluation') {
    const canEvaluate = plan?.base_ready || training?.models.some((model) => model.status === 'done' && model.has_files)
    if (canEvaluate && !plan?.missing_packages?.length) {
      return {
        action: 'evaluate',
        title: plan?.base_ready
          ? '기본 모델과 평가 질문을 선택해 정답을 놓친 질문을 확인하세요. 학습은 필요 없습니다.'
          : '평가용 질문으로 검색 모델의 성능을 비교하세요.',
        button: '모델 평가 열기',
      }
    }
    return {
      action: 'beir',
      title: '문서와 질문, 정답을 BEIR 형식으로 받아 외부 모델을 평가할 수 있습니다.',
      button: '평가 파일 내보내기',
    }
  }
  if (plan && plan.train_queries < MIN_TRAIN_QUERIES) {
    return {
      action: 'split',
      title: `검증·평가를 빼면 학습 질문이 ${plan.train_queries}개입니다. 최소 ${MIN_TRAIN_QUERIES}개가 되도록 분할을 확인하거나 질문을 추가하세요.`,
      button: '학습 질문 확인',
    }
  }
  if (training?.models.some((model) => model.status === 'done') && !training.data_changed) {
    return { action: 'models', title: '학습 전후의 점수와 놓친 질문을 비교해 보세요.', button: '학습 결과 보기' }
  }
  if (embedding && open.some((check) => check.key === 'no_negative')) {
    return {
      action: 'mine',
      title: '정답과 비슷한 오답을 추가하면 모델이 차이를 배우는 데 도움이 됩니다.',
      button: '오답 후보 확인',
    }
  }
  return {
    action: 'train',
    title: plan?.blocked || '학습에 쓸 데이터와 모델, 예상 시간을 확인하세요.',
    button: '학습 계획 열기',
  }
}

export function miningCounts(pool: number, target: number, trainingNegatives?: number) {
  return { pool: Math.max(pool, target), target, used: trainingNegatives }
}
