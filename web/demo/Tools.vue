<!-- 로컬 데모 전용 모델 카탈로그 · 스튜디오 · 실행 환경 -->
<script setup>
import { ref, computed } from 'vue'
import { Boxes, ChevronRight, Workflow, ArrowRight, Play, Settings } from '@lucide/vue'
import { id, state, collections, go, replace, record } from './store'
const tabs = {
  library: ['학습 버전', '서빙 현황', '모델 관계', '정리'],
  studio: ['워크플로우', '실행 기록', '사람 확인'],
  settings: ['시스템 모델', '작업 실행기', '상태', '화면'],
}
const tab = ref(0),
  prompt = ref(''),
  target = ref('classify'),
  threshold = ref(0.8),
  input = ref(''),
  draft = ref(false)
const models = computed(() => collections.value.filter((d) => ['classify', 'search'].includes(d.kind)))
const log = computed(() => state.events.filter((e) => e.run && !e.undone))
function flow() {
  const d = models.value.find((d) => d.id === target.value)
  replace(
    'flows',
    [
      {
        uid: Date.now(),
        prompt: prompt.value,
        dataset: d.name,
        target: target.value,
        threshold: threshold.value,
        live: false,
      },
      ...state.flows,
    ],
    '워크플로우 생성',
  )
  draft.value = false
  prompt.value = ''
}
function toggle(f) {
  replace(
    'flows',
    state.flows.map((x) => (x === f ? { ...x, live: !x.live } : x)),
    f.live ? '배포 중지' : '데모 배포',
  )
}
function execute(f) {
  const score = input.value.length > 12 ? 0.91 : 0.62
  record(f.prompt + ' · 실행 예시 ' + Math.round(score * 100) + '%', {
    run: true,
    input: input.value,
    review: score < f.threshold,
  })
  input.value = ''
}
function configure(key, value) {
  replace('settings', { ...state.settings, [key]: value }, '데모 환경 변경 · ' + key)
}
</script>
<template>
  <div class="heading">
    <h1>{{ { library: '모델 관리', studio: '스튜디오', settings: '시스템 설정' }[id] }}</h1>
    <span class="badge">시뮬레이션</span>
  </div>
  <div class="tabs">
    <button v-for="(t, i) in tabs[id]" :key="t" :class="{ chosen: tab === i }" @click="tab = i">{{ t }}</button>
  </div>
  <section class="panel box">
    <template v-if="id === 'library'">
      <h2>{{ tabs.library[tab] }}</h2>
      <p>분류와 검색 데이터셋의 예시 모델입니다. 실제 모델 파일을 내려받거나 삭제하지 않습니다.</p>
      <template v-for="d in models" :key="d.id">
        <button
          v-if="tab !== 1 || state.versions[d.id]?.some((x) => x.loaded)"
          class="entry full"
          @click="go(d.id + (tab === 1 ? '/serving' : '/models'))"
        >
          <Boxes />
          <div class="grow">
            <b>{{ d.name }}</b
            ><small v-if="tab === 2"
              >{{ d.kind === 'classify' ? 'KLUE-RoBERTa' : 'BGE-M3' }} → {{ d.name }} → 학습 버전
              {{ state.versions[d.id]?.length || 2 }}개</small
            >
            <small v-else
              >버전 {{ state.versions[d.id]?.length || 2 }}개 · 서빙
              {{ state.versions[d.id]?.filter((v) => v.loaded).length || 0 }}개</small
            >
          </div>
          <ChevronRight />
        </button>
      </template>
      <p v-if="tab === 1 && !Object.values(state.versions).some((v) => v.some((x) => x.loaded))">
        현재 서빙 중인 모델이 없습니다.
      </p>
      <button
        class="btn"
        v-if="tab === 3"
        :disabled="!Object.keys(state.versions).length"
        @click="replace('versions', {}, '모델을 초기 예시로 복원')"
      >
        생성한 데모 버전과 서빙 상태 초기화
      </button>
    </template>
    <template v-if="id === 'studio'">
      <template v-if="tab === 0">
        <div class="line">
          <h2>워크플로우</h2>
          <button class="primary" @click="draft = !draft">{{ draft ? '목록으로' : '새 워크플로우' }}</button>
        </div>
        <p>입력 → 데이터셋 모델 → 신뢰도 기준 → 자동 처리 또는 사람 확인</p>
        <div class="form" v-if="draft">
          <label
            >작업 요청<textarea rows="3" v-model="prompt" placeholder="고객 문의를 주제에 따라 분류해 줘." />
          </label>
          <label
            >사용할 모델<select v-model="target">
              <option v-for="d in models" :key="d.id" :value="d.id">{{ d.name }} · 최신 버전</option>
            </select></label
          >
          <label
            >사람 확인 기준 {{ Math.round(threshold * 100) }}% 미만<input
              type="range"
              v-model.number="threshold"
              min="0"
              max="1"
              step=".05"
          /></label>
          <button class="primary" :disabled="!prompt.trim()" @click="flow">흐름 만들기</button>
        </div>
        <template v-else>
          <div class="empty" v-if="!state.flows.length"><Workflow />첫 워크플로우를 만들어 보세요.</div>
          <div v-for="f in state.flows" :key="f.uid" class="sample">
            <div class="line">
              {{ f.prompt }}<button class="btn" @click="toggle(f)">{{ f.live ? '배포 중지' : '데모 배포' }}</button>
            </div>
            <small>{{ f.dataset }} → {{ Math.round(f.threshold * 100) }}% 미만은 사람 확인</small>
            <div class="cluster" v-if="f.live">
              <label class="input grow"><input v-model="input" placeholder="시험할 문장" /></label
              ><button
                class="primary"
                :disabled="!input.trim()"
                @click="
                  () => {
                    execute(f)
                    tab = 1
                  }
                "
              >
                <Play />실행
              </button>
            </div>
          </div></template
        >
      </template>
      <template v-else
        ><h2>{{ tabs.studio[tab] }}</h2>
        <p>12자 이하 입력은 62%, 더 긴 입력은 91%로 가정합니다.</p>
        <div class="entry" v-for="e in log.filter((e) => tab === 1 || e.review)" :key="e.id">
          <div class="grow">
            {{ e.input }}<small>{{ e.text }} · {{ e.review ? '검토 대기' : '처리 완료' }}</small>
          </div>
          <button
            v-if="e.review"
            class="btn"
            @click="
              () => {
                e.review = false
                record('사람 확인 완료')
              }
            "
          >
            확인 완료
          </button>
        </div>
        <p v-if="!log.some((e) => tab === 1 || e.review)">해당하는 실행이 없습니다.</p></template
      >
    </template>
    <template v-if="id === 'settings'">
      <h2>{{ tabs.settings[tab] }}</h2>
      <p>예시 환경에만 적용됩니다. 실제 TADA의 API 키와 실행 환경은 변경하지 않습니다.</p>
      <template v-if="tab === 0"
        ><div
          class="entry"
          v-for="[k, label] in [
            ['llm', 'TADA 에이전트'],
            ['embed', '임베딩 모델'],
            ['judge', '판정 모델'],
          ]"
          :key="k"
        >
          <Boxes /><b class="grow">{{ label }}</b
          ><button class="btn" @click="configure(k, !state.settings[k])">
            {{ state.settings[k] ? '연결 끄기' : '연결 켜기' }}
          </button>
        </div></template
      >
      <div v-if="tab === 1" class="form">
        <label
          >동시 작업 수 {{ state.settings.workers
          }}<input
            type="range"
            min="1"
            max="8"
            :value="state.settings.workers"
            @change="configure('workers', Number($event.target.value))"
        /></label>
        <label
          >기본 연산 장치<select :value="state.settings.device" @change="configure('device', $event.target.value)">
            <option>자동</option>
            <option>CPU</option>
            <option>MPS</option>
          </select></label
        >
      </div>
      <template v-if="tab === 2"
        ><p>데모 작업 실행기 {{ state.settings.workers }}개 · 장치 {{ state.settings.device }}</p>
        <p>
          임베딩 {{ state.settings.embed ? '연결' : '꺼짐' }} · 판정 {{ state.settings.judge ? '연결' : '꺼짐' }} ·
          에이전트 {{ state.settings.llm ? '연결' : '꺼짐' }}
        </p></template
      >
      <label v-if="tab === 3"
        ><input type="checkbox" :checked="state.settings.dense" @change="configure('dense', $event.target.checked)" />
        목록을 촘촘하게 표시</label
      >
    </template>
  </section>
</template>
