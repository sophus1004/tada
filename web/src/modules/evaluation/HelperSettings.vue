<!--
  평가 에이전트의 작업 계획 카드. 에이전트 창이 처음(실행 없음)에 [시작]과 함께 보이고,
  끝난 뒤 머리의 [설정] · 허락 카드의 [설정]으로 다시 연다. 값을 바꾸면 바로 데이터셋 설정에 저장한다(PATCH /datasets/{id}/settings).
    채점        사람에게 넘길 범위: 채점기가 '성공'을 이 확률 사이로 본 판정은 사람에게 넘긴다
                (정답 없는 어려운 판정 · 채점기 검증의 넘기기 곡선이 이 범위를 쓴다)
  단계 옆 값(summary): failure_examples '시험 3 · 비용 어림'.
  범위는 진단(정답 없는 어려운 판정)을 바꾸므로 저장 뒤 진단 · 머리가 다시 읽는다.
-->
<script setup lang="ts">
import { Scale } from '@lucide/vue'
import { computed, reactive, ref, watch } from 'vue'

import SettingsCard from '@/system/helper/SettingsCard.vue'
import SettingsField from '@/system/helper/SettingsField.vue'
import SettingsGroup from '@/system/helper/SettingsGroup.vue'
import { notifyHelperChanged } from '@/system/helper/helperSignals'
import { errorMessage } from '@/system/http'
import { Segmented, type SegmentedOption } from '@/system/ui/segmented'

import { getDataset, updateSettings } from '@/modules/evaluation/api'
import type { SettingsRead } from '@/modules/evaluation/types'

const props = defineProps<{
  datasetId: number
  startable: boolean
  canStart: boolean
  closable: boolean
}>()

const emit = defineEmits<{
  start: []
  close: []
  // 단계 열쇠 → 그 단계의 값 글 (에이전트 창의 단계 줄 옆)
  summary: [values: Record<string, string>]
}>()

// 고를 넘길 범위 (기본은 백엔드 evaluation/models.py와 같은 0.25 ~ 0.75)
const BANDS: [number, number][] = [
  [0.35, 0.65],
  [0.25, 0.75],
  [0.15, 0.85],
]
const DEFAULT_BAND = '0.25-0.75'

// 허락 단계 옆의 값
const PERMISSION_SUMMARY = { failure_examples: '시험 3 · 비용 어림' }

const form = reactive<SettingsRead>({ handoff_low: 0.25, handoff_high: 0.75 })
const loaded = ref(false)
const saving = ref(false)
const error = ref<string | null>(null)

function bandKey(low: number, high: number): string {
  return `${low.toFixed(2)}-${high.toFixed(2)}`
}

const bandOptions = computed<SegmentedOption<string>[]>(() => {
  const values = BANDS.map(([low, high]) => bandKey(low, high))
  const current = bandKey(form.handoff_low, form.handoff_high)
  const all = values.includes(current) ? BANDS : [...BANDS, [form.handoff_low, form.handoff_high] as [number, number]]
  return all.map(([low, high]) => ({ value: bandKey(low, high), label: `${low.toFixed(2)} ~ ${high.toFixed(2)}` }))
})

const band = computed({
  get: () => bandKey(form.handoff_low, form.handoff_high),
  set: (value: string) => {
    const [low, high] = value.split('-').map(Number)
    void save({ handoff_low: low, handoff_high: high })
  },
})

function fill(settings: SettingsRead): void {
  Object.assign(form, settings)
  emit('summary', { ...PERMISSION_SUMMARY })
}

async function load(): Promise<void> {
  loaded.value = false
  error.value = null
  try {
    fill((await getDataset(props.datasetId)).settings)
    loaded.value = true
  } catch (failure) {
    error.value = errorMessage(failure)
  }
}

async function save(next: SettingsRead): Promise<void> {
  if (!loaded.value) return
  saving.value = true
  error.value = null
  try {
    fill(await updateSettings(props.datasetId, next))
    notifyHelperChanged()
  } catch (failure) {
    error.value = errorMessage(failure)
  } finally {
    saving.value = false
  }
}

/** [기본값]: 넘길 범위를 0.25 ~ 0.75로. */
function reset(): void {
  if (band.value !== DEFAULT_BAND) band.value = DEFAULT_BAND
}

watch(() => props.datasetId, load, { immediate: true })
</script>

<template>
  <SettingsCard
    :saving="saving"
    :error="error"
    note="허락은 그 단계에서 따로"
    :startable="startable"
    :can-start="canStart && loaded"
    :closable="closable"
    data-evaluation-helper-settings
    @reset="reset"
    @start="emit('start')"
    @close="emit('close')"
  >
    <SettingsGroup :icon="Scale" title="채점">
      <SettingsField label="넘길 범위" hint="'성공' 확률 이 사이 → 사람에게">
        <Segmented v-model="band" :options="bandOptions" label="넘길 범위" :disabled="!loaded" data-field="helper-band" />
      </SettingsField>
    </SettingsGroup>
  </SettingsCard>
</template>
