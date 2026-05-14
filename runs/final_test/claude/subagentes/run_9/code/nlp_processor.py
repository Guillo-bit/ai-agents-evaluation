import openai
import json
import time
import re

prompt_version = "v1.0"


class NLPProcessor:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key)

    def _build_prompt(self, text, source_type):
        system_message = (
            "Eres un analista de hospitalidad. Analiza el siguiente comentario "
            "de un huésped y devuelve ÚNICAMENTE un JSON válido con las claves: "
            "sentiment, topic, confidence, language."
        )

        if source_type == "WEB":
            source_type_label = "reseña web pública"
        else:
            source_type_label = "encuesta interna del hotel"

        truncated_text = text[:500]

        user_message = (
            f"Este comentario proviene de una {source_type_label}.\n\n"
            f"Comentario: \"{truncated_text}\"\n\n"
            f"Devuelve ÚNICAMENTE un JSON válido con el siguiente formato:\n"
            f"{{\n"
            f"  \"sentiment\": \"Positivo\" | \"Neutral\" | \"Negativo\",\n"
            f"  \"topic\": \"Staff\" | \"Limpieza\" | \"Comida\" | \"Precio\" | \"Instalaciones\" | \"Check-in/out\",\n"
            f"  \"confidence\": float entre 0.0 y 1.0,\n"
            f"  \"language\": \"código ISO 639-1\"\n"
            f"}}"
        )

        return system_message, user_message

    def _parse_response(self, content):
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError):
            pass

        try:
            match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if match:
                return json.loads(match.group())
        except (json.JSONDecodeError, TypeError):
            pass

        return None

    def _validate_result(self, result):
        if not isinstance(result, dict):
            return False

        required_keys = {"sentiment", "topic", "confidence", "language"}
        if not required_keys.issubset(result.keys()):
            return False

        allowed_sentiments = {"Positivo", "Neutral", "Negativo"}
        if result.get("sentiment") not in allowed_sentiments:
            return False

        allowed_topics = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}
        if result.get("topic") not in allowed_topics:
            return False

        try:
            confidence = float(result["confidence"])
            if not (0.0 <= confidence <= 1.0):
                return False
        except (ValueError, TypeError):
            return False

        if not isinstance(result.get("language"), str) or len(result["language"]) < 2:
            return False

        return True

    def _fallback_analysis(self, text):
        return {
            "sentiment": "Neutral",
            "topic": "Instalaciones",
            "confidence": 0.0,
            "language": "es",
        }

    def analyze_single(self, text, source_type):
        system_message, user_message = self._build_prompt(text, source_type)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]

        for attempt in range(2):
            try:
                start_time = time.time()
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    top_p=1,
                    messages=messages,
                )
                latency_ms = round((time.time() - start_time) * 1000, 2)

                content = response.choices[0].message.content
                result = self._parse_response(content)

                if result and self._validate_result(result):
                    result["confidence"] = float(result["confidence"])
                    return result, "SUCCESS", latency_ms

            except Exception:
                latency_ms = round((time.time() - start_time) * 1000, 2) if 'start_time' in dir() else 0.0
                return self._fallback_analysis(text), "FAILED", latency_ms

        return self._fallback_analysis(text), "FAILED", latency_ms

    def analyze_batch(self, records, db_manager, progress_callback=None):
        total = len(records)
        success_count = 0
        failed_count = 0

        batch_size = 10
        for batch_start in range(0, total, batch_size):
            batch = records[batch_start:batch_start + batch_size]

            for i, record in enumerate(batch):
                current_index = batch_start + i
                unified_id = record["id"]
                text = record["text"]
                source_type = record["source_type"]
                rating = record["rating"]

                result, status, latency_ms = self.analyze_single(text, source_type)

                sentiment = result["sentiment"]
                topic = result["topic"]
                confidence = result["confidence"]

                inconsistency_flag = 0
                if rating >= 4 and sentiment == "Negativo":
                    inconsistency_flag = 1
                elif rating <= 2 and sentiment == "Positivo":
                    inconsistency_flag = 1

                db_manager.insert_analysis(
                    unified_id, sentiment, topic, confidence,
                    inconsistency_flag, status
                )

                event_description = f"Analyzed record {unified_id}: {sentiment} / {topic}"
                db_manager.log_event(event_description, latency_ms, status, prompt_version)

                if status == "SUCCESS":
                    success_count += 1
                else:
                    failed_count += 1

                if progress_callback is not None:
                    progress_callback(current_index + 1, total)

        return {
            "total": total,
            "success": success_count,
            "failed": failed_count,
        }
