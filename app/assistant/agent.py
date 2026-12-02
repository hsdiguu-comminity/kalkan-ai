from typing import Any, Dict, List, Optional
from app.assistant.prompts import SYSTEM_PROMPT, USER_ANALYSIS_TEMPLATE
from app.assistant.response_format import AssistantResponse, RiskLevel


class KalkanAssistantAgent:
    def __init__(
        self,
        llm_client: Any = None,
        tools_executor: Optional[Any] = None,
        retriever: Optional[Any] = None,
        guardrails: Optional[Any] = None,
    ):
        self.llm_client = llm_client
        self.tools_executor = tools_executor
        self.retriever = retriever
        self.guardrails = guardrails

    async def run(
        self,
        user_input: str,
        image_bytes: Optional[bytes] = None,
        url: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> AssistantResponse:
        if self.guardrails:
            is_safe, warning_msg = await self.guardrails.validate(user_input)
            if not is_safe:
                return AssistantResponse(
                    risk_level=RiskLevel.HIGH,
                    reasons=["Güvenlik veya hassas veri uyarısı tetiklendi."],
                    message=warning_msg,
                    handoff_required=False,
                )

        tool_findings = "Araç analizi çalıştırılmadı."
        handoff_needed = False
        if self.tools_executor:
            tool_result = await self.tools_executor.execute(
                text=user_input, image=image_bytes, url=url
            )
            tool_findings = tool_result.get("summary", "")
            handoff_needed = tool_result.get("handoff_required", False)

        rag_context = "Ek bilgi tabanı kaydı bulunamadı."
        sources: List[str] = []
        if self.retriever:
            docs = await self.retriever.search(query=user_input)
            rag_context = "\n".join([d.content for d in docs])
            sources = [d.source for d in docs]

        formatted_prompt = USER_ANALYSIS_TEMPLATE.format(
            user_input=user_input,
            tool_findings=tool_findings,
            rag_context=rag_context,
        )

        llm_output = await self._generate_response(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=formatted_prompt,
            history=chat_history or [],
        )

        return AssistantResponse(
            risk_level=llm_output.get("risk_level", RiskLevel.UNKNOWN),
            reasons=llm_output.get("reasons", []),
            message=llm_output.get("message", ""),
            handoff_required=handoff_needed,
            sources=sources or None,
        )

    async def _generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        if self.llm_client is None:
            return {
                "risk_level": RiskLevel.UNKNOWN,
                "reasons": ["LLM istemcisi henüz yapılandırılmadı."],
                "message": "İsteğiniz alındı ancak dil modeli bağlantısı henüz aktif değil.",
            }
        return await self.llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
        )