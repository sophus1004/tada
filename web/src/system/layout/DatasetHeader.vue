<!-- 작업 유형에 관계없이 같은 위치에서 데이터셋의 상태와 다음 작업을 찾는다. -->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { ArrowLeft, Download, LoaderCircle, Plus, Sparkles } from '@lucide/vue'
import { fmt } from '@/system/format'
import { isHelperOpen, isHelperFolded, isHelperOverlaid, toggleHelper } from '@/system/helper/helperSignals'
import DatasetTile from '@/system/layout/DatasetTile.vue'
import DatasetStar from '@/system/layout/DatasetStar.vue'
import { Button } from '@/system/ui/button'
import { datasetSection } from '@/system/datasetNavigation'

export interface DatasetLink {
  key: string
  name: string
  routeName: string
  count?: number
}
const props = defineProps<{
  kind: string
  dataset: { id: number; name: string }
  tabs: DatasetLink[]
  modelTabs?: DatasetLink[]
  busy?: string | null
  pending?: number | null
  documentsFirst?: boolean
  rememberList?: boolean
  hasMap?: boolean
  manual?: boolean
}>()
defineEmits<{ export: [] }>()
const route = useRoute()
const panelVisible = computed(() => isHelperOpen.value && !(isHelperOverlaid.value && isHelperFolded.value))
const base = computed(() => `/${props.kind}/${props.dataset.id}`)
const tab = computed(() => String(route.name).slice(props.kind.length + 1))
const section = computed(() => datasetSection(tab.value))
const previous = ref<Record<string, string>>({})
watch(base, () => {
  previous.value = {}
})
watch(
  () => route.fullPath,
  (path) => {
    if (!route.path.startsWith(base.value + '/')) return
    previous.value[section.value] = path
    if (props.rememberList && tab.value === 'data' && route.query.view !== 'map') previous.value.list = path
  },
  { immediate: true },
)
const dataPath = computed(() => previous.value.list || base.value + '/data' + (props.documentsFirst ? '?view=documents' : ''))
const groups = computed(() => [
  { key: 'diagnosis', name: '진단', to: base.value + '/diagnosis' },
  { key: 'data', name: '데이터', to: previous.value.data || dataPath.value },
  { key: 'work', name: '수정 및 검토', to: base.value + '/work' },
  ...(props.modelTabs
    ? [
        { key: 'training', name: '학습', to: previous.value.training || base.value + '/training' },
        { key: 'models', name: '모델 및 평가', to: previous.value.models || base.value + '/models' },
      ]
    : []),
  { key: 'activity', name: '작업 이력', to: base.value + '/activity' },
])
const links = computed(() => {
  const list = props.tabs
    .filter((item) => datasetSection(item.key) === section.value)
    .map((item) => ({
      ...item,
      active: tab.value === item.key && !(item.key === 'data' && route.query.view === 'map'),
      to: item.key === 'data' ? dataPath.value : base.value + '/' + item.key,
      name:
        (
          {
            data: '전체 목록',
            splits: '데이터 분할',
            work: '수정 방법',
            diagnosis: '검사 결과',
            labels: '라벨 관리',
          } as Record<string, string>
        )[item.key] ?? item.name,
    }))
  if (section.value === 'models')
    return (props.modelTabs ?? []).map((item) => ({
      ...item,
      active: route.name === item.routeName || (item.key === 'versions' && tab.value === 'model'),
      to: base.value + '/models' + (item.key === 'versions' ? '' : '/' + item.key),
    }))
  if (section.value === 'data' && props.hasMap)
    list.splice(1, 0, {
      key: 'map',
      name: '의미 지도',
      routeName: props.kind + '-data',
      active: tab.value === 'data' && route.query.view === 'map',
      to: base.value + '/data?view=map',
    })
  if (section.value === 'work' && props.manual)
    list.push({
      key: 'review',
      name: '직접 검토',
      routeName: props.kind + '-review',
      active: tab.value === 'review',
      to: base.value + '/review',
    })
  return list.length > 1 ? list : []
})
</script>
<template>
  <header class="dataset-heading" :data-mode-head="route.meta.mode || 'data'">
    <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-ui text-muted-foreground">
      <RouterLink
        :to="{ name: 'datasets', query: { type: kind } }"
        class="inline-flex shrink-0 items-center gap-1.5 font-semibold hover:text-primary"
        ><ArrowLeft class="size-4" />데이터셋</RouterLink
      >
      <slot name="facts" />
    </div>
    <div class="mt-4 flex flex-wrap items-center justify-between gap-3">
      <div class="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-2">
        <DatasetTile :kind="kind" />
        <h1 class="min-w-0 wrap-anywhere text-[25px] font-bold tracking-tight">{{ dataset.name }}</h1>
        <DatasetStar :path="base" :name="dataset.name" />
        <slot name="badges" />
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <Button size="lg" variant="outline" as-child
          ><RouterLink :to="base + '/add'" data-action="add-data"><Plus />데이터 추가</RouterLink></Button
        >
        <Button
          v-if="section !== 'models'"
          size="lg"
          :variant="panelVisible ? 'outline' : 'default'"
          :aria-pressed="panelVisible"
          :class="{ 'bg-accent text-accent-foreground': panelVisible }"
          data-action="helper-toggle"
          title="에이전트 열기 / 닫기 (⌘J 또는 Ctrl+J)"
          @click="toggleHelper"
        >
          <Sparkles />
          <span class="@max-[26rem]:hidden">{{ section === 'training' ? '학습 에이전트' : panelVisible ? '에이전트 닫기' : '에이전트에게 맡기기' }}</span>
          <span class="hidden @max-[26rem]:inline">에이전트</span>
        </Button>
        <Button variant="outline" size="lg" data-action="open-export" @click="$emit('export')"
          ><Download />내보내기</Button
        >
        <slot name="menu" />
      </div>
    </div>
    <nav class="work-tabs mt-3" aria-label="데이터셋 작업" data-mode-switch>
      <RouterLink
        v-for="item in groups"
        :key="item.key"
        :to="item.to"
        :aria-current="section === item.key ? 'page' : undefined"
        :data-mode="item.key"
        :data-tab="item.key"
      >
        {{ item.name }}
        <span
          v-if="item.key === 'work' && pending"
          class="count-pill"
          :title="manual ? '문제가 남은 항목' : '검토 대기 중인 제안'"
          >{{ fmt(pending) }}</span
        >
        <span
          v-if="item.key === 'training' && busy"
          class="inline-flex items-center gap-1 text-meta text-primary"
          data-mode-busy
          ><LoaderCircle class="size-3.5 animate-spin" />{{ busy }}</span
        >
      </RouterLink>
    </nav>
    <nav v-if="links.length" class="work-subtabs mt-4" aria-label="세부 작업">
      <RouterLink
        v-for="link in links"
        :key="link.key"
        :to="link.to"
        :aria-current="link.active ? 'page' : 'false'"
        :data-tab="section === 'models' ? 'models-' + link.key : link.key"
      >
        {{ link.name
        }}<span v-if="link.count != null && Number.isFinite(link.count)" class="count-pill">{{ fmt(link.count) }}</span>
      </RouterLink>
    </nav>
  </header>
</template>
