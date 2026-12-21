<!-- ChatGPT 로그인과 모델 적용을 분리한다. 기존 공급자는 사용자가 기본을 바꾸기 전까지 유지한다. -->
<script setup lang="ts">
import { ArrowUpRight, LoaderCircle, Star } from '@lucide/vue'
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { deleteConnection } from '@/system/api'
import { ApiError, errorMessage, request } from '@/system/http'
import type { ConnectionRead } from '@/system/types'
import { Button } from '@/system/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/system/ui/dialog'

interface Account {
  id: string
  email: string
  active: boolean
  granted: boolean
  paused: boolean
  welcome: boolean
  connection_id: number | null
  model: string | null
  can_login: boolean
}
const props = defineProps<{ rows: ConnectionRead[] | null }>()
const emit = defineEmits<{ changed: [] }>()
const route = useRoute()
const router = useRouter()
const base = '/api/v1/chatgpt'
const usage = 'https://chatgpt.com/settings/usage'
const profiles = ref<Account[]>([])
const selected = ref('')
const profile = computed(() => profiles.value.find((a) => a.id === selected.value))
const activeRow = computed(() => props.rows?.find((r) => r.id != null && r.id === profile.value?.connection_id))
const choices = ref<Record<string, string>>({})
const model = ref('')
const busy = ref(false)
const welcome = ref(false)
const message = ref('')
const failure = ref('')
const current = computed(() => props.rows?.find((r) => r.is_default))
const isLocal = window.location.hostname === '127.0.0.1'
const returning: Record<string, string> = {
  invalid: '로그인 요청이 만료됐거나 시작한 브라우저와 다릅니다. 다시 로그인하세요.',
  denied: '로그인을 취소했습니다. 기존 연결은 유지됩니다.',
  failed: '인증을 완료하지 못했습니다. 계정과 네트워크를 확인하고 다시 시도하세요.',
}

async function run(action: () => Promise<void>) {
  if (busy.value) return
  busy.value = true
  message.value = ''
  failure.value = ''
  try {
    await action()
  } catch (e) {
    failure.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
async function loadChoices() {
  choices.value = {}
  model.value = ''
  const account = profile.value
  if (!account?.active || !account.granted || account.paused) return
  welcome.value = account.welcome
  const list = await request<Record<string, string>>('GET', base + '/' + account.id + '/models')
  if (!Object.keys(list).length)
    throw new ApiError('계정에서 사용할 수 있는 모델이 없습니다. 구독과 워크스페이스 권한을 확인하세요.', 403)
  choices.value = list
  model.value = account.model && Object.hasOwn(list, account.model) ? account.model : Object.keys(list)[0]
}
async function load() {
  profiles.value = await request<Account[]>('GET', base + '/profiles')
  if (!profile.value)
    selected.value =
      profiles.value.find((a) => a.connection_id === current.value?.id)?.id ?? profiles.value[0]?.id ?? ''
  await loadChoices()
}
function login(id?: string) {
  void run(async () => {
    const result = await request<{ url: string }>('POST', base + '/login', { body: { profile: id ?? null } })
    const url = new URL(result.url)
    if (url.origin !== 'https://auth.openai.com' || url.pathname !== '/api/accounts/authorize')
      throw new ApiError('로그인 주소가 올바르지 않습니다.', 400)
    window.location.assign(url.href)
  })
}
function action(name: 'connect' | 'logout' | 'resume' | 'remove', makeDefault = false) {
  const account = profile.value
  if (!account) return
  if (
    name === 'logout' &&
    !window.confirm(
      '이 계정에서 로그아웃할까요? 이 연결을 쓰는 작업은 다음 요청부터 중단됩니다. 다른 LLM으로 자동 전환하지 않습니다.',
    )
  )
    return
  if (name === 'remove' && !window.confirm('이 ChatGPT 모델을 목록에서 삭제할까요? 로그인 등록은 유지됩니다.')) return
  void run(async () => {
    if (name === 'remove' && account.connection_id) {
      await deleteConnection(account.connection_id)
      message.value = '모델 연결을 삭제했습니다.'
    } else {
      const result = await request<{ revoked?: boolean } | null>('POST', base + '/' + account.id + '/' + name, {
        body: name === 'connect' ? { model: model.value, make_default: makeDefault } : {},
      })
      if (name === 'logout')
        message.value = result?.revoked
          ? '로그아웃했습니다.'
          : '이 PC에서 로그아웃했습니다. 서버의 세션 종료를 확인하지 못했습니다. ChatGPT 설정에서 연결을 확인하세요.'
      else if (name === 'resume')
        message.value = '새 요청을 허용했습니다. 멈춘 작업은 진행 상황을 확인한 뒤 직접 다시 실행하세요.'
      else message.value = makeDefault ? 'ChatGPT 구독을 기본 LLM으로 설정했습니다.' : 'ChatGPT 모델을 저장했습니다.'
    }
    emit('changed')
    await load()
  })
}
function dismiss() {
  welcome.value = false
  if (profile.value)
    void request('POST', base + '/' + profile.value.id + '/welcome', { body: {} }).catch(() => {
      failure.value = '안내 확인 상태를 저장하지 못했습니다.'
    })
}
onMounted(() => {
  const outcome = String(route.query.chatgpt ?? '')
  if (outcome) {
    selected.value = String(route.query.profile ?? '')
    const query = { ...route.query }
    delete query.chatgpt
    delete query.profile
    void router.replace({ query })
  }
  if (!isLocal) return
  void run(async () => {
    if (returning[outcome]) failure.value = returning[outcome]
    await load()
    if (outcome === 'connected' && profile.value?.granted && !profile.value.connection_id)
      message.value = '로그인했습니다. 모델을 선택하고 기본 LLM으로 설정하세요.'
  })
})
</script>
<template>
  <div class="space-y-3 border-b bg-muted/30 px-4 py-4 text-ui" data-chatgpt-plan>
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="min-w-0 space-y-1">
        <div class="flex flex-wrap items-center gap-2">
          <b class="text-body">ChatGPT 구독</b>
          <span
            v-if="current?.provider === 'chatgpt' && current.check?.ok"
            class="rounded-md bg-accent px-2 py-0.5 text-meta font-semibold text-accent-foreground"
            >ChatGPT 구독 사용 중</span
          >
          <a
            :href="usage"
            target="_blank"
            rel="noreferrer"
            class="inline-flex items-center gap-1 font-semibold text-primary"
            >사용량 관리<ArrowUpRight class="size-3.5"
          /></a>
          <LoaderCircle v-if="busy" class="size-4 animate-spin" />
        </div>
        <p class="text-muted-foreground">API 키 없이 연결합니다. 구독 한도와 계정의 크레딧 설정이 적용됩니다.</p>
      </div>
      <Button
        v-if="isLocal"
        :disabled="busy"
        data-oai-siwc-button
        class="rounded-full bg-foreground px-5 text-background hover:bg-foreground/90"
        @click="login()"
        >{{ profiles.length ? '다른 ChatGPT 계정 추가' : 'Continue with ChatGPT' }}</Button
      >
    </div>
    <p v-if="!isLocal" class="text-warning-ink">로그인과 계정 관리는 서버 PC의 127.0.0.1 주소에서 진행하세요.</p>
    <div v-if="profile" class="space-y-3">
      <div class="flex flex-wrap items-center gap-2">
        <select
          v-model="selected"
          :disabled="busy"
          class="max-w-full rounded-lg border bg-card px-3 py-2"
          aria-label="ChatGPT 계정"
          @change="run(loadChoices)"
        >
          <option v-for="(a, i) in profiles" :key="a.id" :value="a.id">{{ a.email }} · 연결 {{ i + 1 }}</option>
        </select>
        <span v-if="activeRow?.is_default" class="text-primary">기본 LLM</span>
        <Button v-if="profile.active" variant="outline" size="sm" :disabled="busy" @click="action('logout')"
          >로그아웃</Button
        >
        <Button v-if="profile.connection_id" variant="quiet" size="sm" :disabled="busy" @click="action('remove')"
          >모델 연결 삭제</Button
        >
      </div>
      <div v-if="!profile.active || !profile.granted" class="flex flex-wrap items-center gap-2">
        <span>{{
          !profile.can_login
            ? '이 컴퓨터에 인증 파일이 없습니다. 새 계정을 연결하세요.'
            : !profile.active
              ? '로그아웃 상태입니다.'
              : '계정에 로그인했지만 구독 사용 권한이 없습니다.'
        }}</span>
        <Button
          v-if="profile.can_login"
          :disabled="busy"
          variant="outline"
          data-oai-siwc-button
          @click="login(profile.id)"
          >{{ profile.active ? '구독 사용 승인' : '다시 로그인' }}</Button
        >
      </div>
      <div v-else-if="profile.paused" class="flex flex-wrap items-center gap-2" role="alert">
        <span class="text-warning-ink"
          >한도에 도달해 새 요청을 멈췄습니다. 사용량과 한도 초기화 시점을 확인하세요.</span
        >
        <Button as-child><a :href="usage" target="_blank" rel="noreferrer">사용량 관리</a></Button>
        <Button :disabled="busy" variant="outline" @click="action('resume')">새 요청 허용</Button>
      </div>
      <template v-else>
        <div v-if="Object.keys(choices).length" class="flex flex-wrap items-center gap-2">
          <label for="plan-model" class="font-semibold">모델</label>
          <select
            id="plan-model"
            v-model="model"
            :disabled="busy"
            class="max-w-full rounded-lg border bg-card px-3 py-2"
          >
            <option v-for="(label, slug) in choices" :key="slug" :value="slug">{{ label }}</option>
          </select>
          <Button v-if="!activeRow?.is_default" :disabled="busy || !rows" @click="action('connect', true)"
            ><Star />기본 LLM으로 사용</Button
          >
          <Button
            v-if="current && profile.model !== model"
            :disabled="busy"
            variant="outline"
            @click="action('connect')"
            >{{ profile.connection_id ? '모델 변경' : '추가만 하기' }}</Button
          >
        </div>
        <p class="text-muted-foreground">
          기본 LLM으로 선택하면 에이전트와 스튜디오에서 이 구독을 사용합니다. 한도에 도달해도 유료 API로 전환하지
          않습니다.
        </p>
        <p v-if="current && current.provider !== 'chatgpt'" class="text-warning-ink">
          현재 기본 연결은 {{ current.name }}입니다. 기본 연결을 바꾸기 전까지 기존 요금이 적용될 수 있습니다.
        </p>
      </template>
    </div>
    <p v-if="message" role="status" class="text-muted-foreground">{{ message }}</p>
    <div v-if="failure" role="alert" class="flex flex-wrap items-center gap-2 text-danger-ink">
      {{ failure }}
      <Button :disabled="busy" variant="outline" size="sm" @click="run(load)">다시 확인</Button>
      <Button v-if="profile?.active" :disabled="busy" variant="outline" size="sm" @click="login(profile.id)"
        >다시 로그인</Button
      >
    </div>
    <Dialog :open="welcome" @update:open="!$event && dismiss()">
      <DialogContent class="rounded-xl bg-card">
        <DialogHeader>
          <DialogTitle>ChatGPT 구독을 연결했습니다</DialogTitle>
          <DialogDescription
            >선택한 작업의 데이터가 OpenAI로 전송되고, 지원되는 요청은 ChatGPT 사용량을 차감합니다. 계정에서 추가 크레딧
            사용을 허용한 경우 크레딧도 소진될 수 있습니다. 사용량 관리에서 TADA 한도와 크레딧 설정을
            확인하세요.</DialogDescription
          >
        </DialogHeader>
        <div class="flex flex-wrap justify-end gap-2">
          <Button as-child variant="outline"><a :href="usage" target="_blank" rel="noreferrer">사용량 관리</a></Button
          ><Button @click="dismiss">모델 선택하기</Button>
        </div>
      </DialogContent>
    </Dialog>
  </div>
</template>
