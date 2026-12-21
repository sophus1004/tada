<!-- 원문 읽기. 선택한 조각을 나누기 전 본문 안에서 찾고, 같은 원문의 앞뒤 조각으로 이동한다. -->
<script setup lang="ts">
import { BookOpen, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, LoaderCircle, Search, Undo2 } from '@lucide/vue'
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'

import { fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { Button } from '@/system/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/system/ui/dialog'

import { getDocumentOriginal } from '@/modules/retrieval/api'
import { literalOffsets, locatePassage, sourceOffsetInText } from '@/modules/retrieval/data/passage'
import SourcePositions from './SourcePositions.vue'
import type { DocumentOriginalRead } from '@/modules/retrieval/types'

const open = defineModel<boolean>('open', { required: true })
const props = defineProps<{ documentId: number | null, highlight?: string, expectedVersion?: number, sourceOffset?: number }>()
const page = ref<DocumentOriginalRead | null>(null)
const loading = ref(false)
const error = ref('')
const body = ref<HTMLElement>()
const mark = ref<HTMLElement>()
const search = ref('')
const hit = ref(0)
let controller: AbortController | undefined
let trigger: HTMLElement | null = null

const passage = computed(() => page.value?.passage ? locatePassage(page.value.text, page.value.passage) : null)
const changed = computed(() => page.value?.document_id === props.documentId &&
  props.expectedVersion != null && page.value.row_version !== props.expectedVersion)
const term = computed(() => search.value.trim())
const hits = computed(() => literalOffsets(page.value?.text ?? '', term.value))
const range = computed(() => {
  if (term.value) {
    const start = hits.value[hit.value]
    return start === undefined ? null : { start, end: start + term.value.length }
  }
  return typeof passage.value === 'string' ? null : passage.value
})

function moveHit(delta: number): void {
  const count = hits.value.length
  if (count) hit.value = (hit.value + count + delta) % count
}

function onEnter(event: KeyboardEvent): void {
  if (event.isComposing) return
  event.preventDefault()
  moveHit(event.shiftKey ? -1 : 1)
}

function showMark(): void {
  const area = body.value
  if (!area) return
  const target = mark.value
  if (target) {
    const offset = target.getBoundingClientRect().top - area.getBoundingClientRect().top
    area.scrollTop += offset - area.clientHeight / 4
  } else if (!term.value) area.scrollTop = 0
}

watch(term, () => { hit.value = 0 }, { flush: 'sync' })
watch([page, range], showMark, { flush: 'post' })

async function load(id: number | null): Promise<void> {
  if (id === null) return
  if (page.value) body.value?.focus({ preventScroll: true })
  controller?.abort()
  const current = new AbortController()
  controller = current
  loading.value = true
  error.value = ''
  try {
    const result = await getDocumentOriginal(id, current.signal)
    if (current.signal.aborted) return
    page.value = result
    hit.value = 0
    // 같은 문구가 여러 곳에 있으면 검색된 조각 안의 일치부터 보여 준다.
    const literal = id === props.documentId && !changed.value ? props.highlight?.trim() : ''
    search.value = literal || ''
    if (literal) {
      const location = passage.value
      const exact = props.sourceOffset == null ? -1 : hits.value.indexOf(sourceOffsetInText(result.text, props.sourceOffset))
      const first = exact !== -1 ? exact : hits.value.findIndex((offset) => !location || (
        typeof location !== 'string' && offset >= location.start && offset + literal.length <= location.end
      ))
      if (first === -1) search.value = ''
      else hit.value = first
    }
  } catch (cause) {
    if (!current.signal.aborted && !isAbortError(cause)) error.value = errorMessage(cause)
  } finally {
    if (!current.signal.aborted) loading.value = false
  }
}

watch([open, () => props.documentId], ([visible, id], [wasOpen]) => {
  controller?.abort()
  if (!visible) return
  if (!wasOpen) trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null
  page.value = null
  error.value = ''
  loading.value = false
  void load(id)
}, { immediate: true })
onBeforeUnmount(() => controller?.abort())

function focusReader(): void {
  body.value?.focus({ preventScroll: true })
  void nextTick(showMark)
}

function returnFocus(): void {
  trigger?.focus({ preventScroll: true })
}
</script>

<template>
  <Dialog v-model:open="open">
    <DialogContent
      class="flex h-[min(86dvh,860px)] w-[min(800px,calc(100vw-24px))] max-w-none flex-col gap-0 overflow-hidden bg-card p-0 sm:max-w-none"
      data-dialog="original-reader"
      @open-auto-focus.prevent="focusReader"
      @close-auto-focus.prevent="returnFocus"
    >
      <DialogHeader class="shrink-0 gap-1 border-b px-4 py-3 pr-12 text-left sm:px-6 sm:pr-12">
        <DialogTitle class="flex items-center gap-2 text-title">
          <BookOpen class="size-4 shrink-0 text-primary" />
          <span class="shrink-0">원문 읽기</span>
          <span v-if="page" class="truncate text-body font-medium text-muted-foreground" :title="page.title">
            {{ page.title || page.doc_key || '문서' }} #{{ page.root_id }}
          </span>
        </DialogTitle>
        <DialogDescription class="truncate text-ui" aria-live="polite">
          <template v-if="page">
            <span v-if="page.is_trashed" class="text-warning-ink">휴지통 · </span>
            <template v-if="page.group_key">묶음 {{ page.group_key }} · </template>
            {{ page.passage ? '나누기 전 본문' : '저장된 본문' }}
            <template v-if="page.passage"> · 조각 #{{ page.document_id }} {{ page.section }}</template>
          </template>
          <template v-else>저장된 문서 전체를 읽습니다.</template>
        </DialogDescription>
      </DialogHeader>

      <div v-if="page" class="flex flex-wrap items-center gap-2 border-b bg-muted/25 px-4 py-2 sm:px-6">
        <div class="relative flex min-w-0 flex-1 items-center">
          <Search class="pointer-events-none absolute left-2 size-3.5 text-muted-foreground" />
          <input
            v-model="search" type="search" maxlength="5000" placeholder="이 본문에서 찾기" aria-label="이 본문에서 찾기"
            class="h-8 w-full rounded-md border bg-card pr-2 pl-7 text-ui outline-none focus:border-ring focus:ring-2 focus:ring-ring/20"
            @keydown.enter="onEnter"
          />
        </div>
        <template v-if="term">
          <span class="text-meta text-muted-foreground" role="status">{{ hits.length ? `${fmt(hit + 1)} / ${fmt(hits.length)}` : '결과 없음' }}</span>
          <Button variant="outline" size="icon-sm" aria-label="이전 일치" :disabled="hits.length < 2" @click="moveHit(-1)"><ChevronUp /></Button>
          <Button variant="outline" size="icon-sm" aria-label="다음 일치" :disabled="hits.length < 2" @click="moveHit(1)"><ChevronDown /></Button>
        </template>
        <Button v-else-if="range" variant="ghost" size="sm" class="text-primary" @click="showMark">선택한 조각으로</Button>
      </div>
      <p v-if="error" role="alert" class="px-4 py-3 text-ui text-danger-ink">{{ error }}</p>
      <p v-if="changed" role="status" class="border-b bg-warning/10 px-4 py-2 text-ui text-warning-ink">
        선택한 문서가 변경되어 현재 저장된 내용을 표시합니다. 이전 결과와 다를 수 있습니다.
      </p>
      <div ref="body" tabindex="0" aria-label="원문 전체" role="region" :aria-busy="loading"
        class="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-5 [overflow-wrap:anywhere] outline-none focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:ring-inset sm:px-8">
        <div v-if="!page && loading" class="flex items-center justify-center gap-2 py-8 text-ui text-muted-foreground" role="status">
          <LoaderCircle class="size-4 animate-spin" />원문을 불러오는 중
        </div>
        <Button v-else-if="!page && error" variant="outline" @click="load(documentId)">다시 시도</Button>
        <p v-else-if="!page" class="text-ui text-muted-foreground">문서를 선택해 주세요.</p>
        <template v-else>
          <details :key="page.root_id" class="mb-4 text-ui">
            <summary class="cursor-pointer font-medium text-muted-foreground">
              원문 정보 · {{ page.positions.length ? '가져온 위치 ' + fmt(page.positions.length) + '곳' : '파일 위치 미확인' }}
            </summary>
            <SourcePositions :positions="page.positions" :title="page.title" />
            <p v-if="!page.positions.length" class="mt-2 text-muted-foreground">저장된 본문만 확인할 수 있습니다. 이전에 합친 파일과 행은 추정하지 않습니다.</p>
            <dl v-if="page.header || page.doc_key || Object.keys(page.attributes).length" class="mt-2 grid grid-cols-[minmax(0,1fr)_minmax(0,3fr)] gap-2 rounded-md bg-muted/40 p-3">
              <template v-if="page.doc_key"><dt>원래 번호</dt><dd>{{ page.doc_key }}</dd></template>
              <template v-if="page.header"><dt>머리말</dt><dd>{{ page.header }}</dd></template>
              <template v-for="(value, key) in page.attributes" :key="key"><dt>{{ key }}</dt><dd>{{ value }}</dd></template>
            </dl>
          </details>
          <div v-if="typeof passage === 'string'" class="mb-5 rounded-md border bg-muted/40 p-3 text-ui">
            <p class="font-semibold">{{ passage === 'multiple' ? '같은 글이 여러 곳에 있어 위치를 특정할 수 없습니다.' : '현재 조각과 일치하는 부분을 원문에서 찾지 못했습니다.' }}</p>
            <details class="mt-2">
              <summary class="cursor-pointer text-primary">선택한 조각 따로 보기</summary>
              <p class="mt-2 whitespace-pre-wrap">{{ page.passage }}</p>
            </details>
          </div>
          <p class="text-[15px] leading-[1.9] whitespace-pre-wrap" data-original-text><template v-if="range">{{ page.text.slice(0, range.start) }}<mark ref="mark" class="rounded-sm bg-primary/15 text-foreground">{{ page.text.slice(range.start, range.end) }}</mark>{{ page.text.slice(range.end) }}</template><template v-else>{{ page.text }}</template></p>
        </template>
      </div>
      <nav v-if="page && (page.parts > 1 || (page.order === null && page.next_id !== null) || page.document_id !== documentId)"
        class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t px-4 py-3 sm:px-6" aria-label="같은 원문의 조각">
        <Button size="sm" variant="outline" :disabled="loading || !page.previous_id" @click="load(page.previous_id)"><ChevronLeft />이전 조각</Button>
        <span class="text-ui font-medium tabular-nums" role="status">
          <LoaderCircle v-if="loading" class="size-4 animate-spin" aria-label="이동 중" />
          <template v-else-if="page.order !== null">{{ fmt(page.order + 1) }} / {{ fmt(page.parts) }}</template>
          <template v-else>총 {{ fmt(page.parts) }}개</template>
        </span>
        <Button size="sm" variant="outline" :disabled="loading || !page.next_id" @click="load(page.next_id)">{{ page.order === null ? '첫 조각' : '다음 조각' }}<ChevronRight /></Button>
        <Button v-if="page.document_id !== documentId" variant="quiet" size="sm" :disabled="loading" @click="load(documentId)"><Undo2 />처음 선택으로</Button>
      </nav>
    </DialogContent>
  </Dialog>
</template>
