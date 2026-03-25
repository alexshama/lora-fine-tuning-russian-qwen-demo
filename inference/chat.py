"""
Script for running a local chat model in the terminal.
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = "Ты полезный русскоязычный ассистент. Отвечай понятно и по делу."


def format_chat_prompt(tokenizer, messages):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    lines = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "system":
            lines.append(f"System: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
    lines.append("Assistant:")
    return "\n".join(lines)


def load_model_and_tokenizer(base_model_name, lora_model_path=None):
    """
    Load the base model and tokenizer, optionally merging a LoRA adapter.
    """
    print(f"Loading model {base_model_name}...")

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        print(f"\n{'=' * 60}")
        print("USING GPU")
        print(f"{'=' * 60}")
        print(f"GPU device: {device_name}")
        print(f"GPU count: {device_count}")
        print(f"Current GPU: {current_device}")
        for i in range(device_count):
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i} memory: {total_memory:.2f} GB")
        print(f"{'=' * 60}\n")

        torch_dtype = torch.float16
        device_map = "auto"
    else:
        torch_dtype = torch.float32
        device_map = None
        print("\n[WARN] GPU not found, using CPU")
        print("Generation on CPU may be slow.\n")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_model_cache_dir = os.path.join(project_root, "models", base_model_name.replace("/", "_"))
    os.makedirs(base_model_cache_dir, exist_ok=True)

    config_path = os.path.join(base_model_cache_dir, "config.json")
    model_files = [
        os.path.join(base_model_cache_dir, "model.safetensors"),
        os.path.join(base_model_cache_dir, "pytorch_model.bin"),
        os.path.join(base_model_cache_dir, "model.safetensors.index.json"),
        os.path.join(base_model_cache_dir, "pytorch_model.bin.index.json"),
    ]
    has_local_model = os.path.exists(config_path) and any(os.path.exists(path) for path in model_files)

    if has_local_model:
        print(f"Using cached model from {base_model_cache_dir}")
        model_path = base_model_cache_dir
    else:
        print(f"Cached weights not found, model will be loaded from Hugging Face and cached in {base_model_cache_dir}")
        model_path = base_model_name

    tokenizer_config_path = os.path.join(base_model_cache_dir, "tokenizer_config.json")
    if os.path.exists(tokenizer_config_path):
        print("Loading tokenizer from local cache...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_cache_dir)
    else:
        print("Loading tokenizer from Hugging Face...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        tokenizer.save_pretrained(base_model_cache_dir)
        print(f"Tokenizer saved to {base_model_cache_dir}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading model from {model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    if not has_local_model:
        print(f"Saving model to {base_model_cache_dir}...")
        model.save_pretrained(base_model_cache_dir)
        print("Model saved.")

    if torch.cuda.is_available():
        print("\nGPU memory after loading:")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            free = total - reserved
            print(f"  GPU {i}: {allocated:.2f}GB / {reserved:.2f}GB (free: {free:.2f}GB)")

    if lora_model_path and os.path.exists(lora_model_path):
        print(f"Loading LoRA weights from {lora_model_path}...")
        model = PeftModel.from_pretrained(model, lora_model_path)
        model = model.merge_and_unload()
        print("LoRA weights loaded and merged.")
    elif lora_model_path:
        print(f"[WARN] LoRA path {lora_model_path} not found. Using base model only.")

    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_length=512, temperature=0.7, top_p=0.9, top_k=50):
    """
    Generate a response for the provided prompt.
    """
    model_inputs = tokenizer([prompt], return_tensors="pt")

    if hasattr(model, "device"):
        model_inputs = model_inputs.to(model.device)
    elif torch.cuda.is_available():
        model_inputs = model_inputs.to("cuda")

    generation_kwargs = {
        "max_new_tokens": max_length,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": 1.1,
    }
    if temperature and temperature > 0:
        generation_kwargs.update({
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "do_sample": True,
        })
    else:
        generation_kwargs["do_sample"] = False

    with torch.no_grad():
        outputs = model.generate(
            **model_inputs,
            **generation_kwargs,
        )

    prompt_length = model_inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][prompt_length:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def chat_loop(model, tokenizer, system_prompt="", max_length=512, temperature=0.7):
    """
    Run the terminal chat loop.
    """
    print("\n" + "=" * 50)
    print("Chat started.")
    print("Type 'quit', 'exit' or 'q' to leave")
    print("Type 'clear' to reset the conversation")
    print("=" * 50 + "\n")

    conversation_history = []
    if system_prompt:
        conversation_history.append({"role": "system", "content": system_prompt})

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break

            if user_input.lower() == "clear":
                conversation_history = []
                if system_prompt:
                    conversation_history.append({"role": "system", "content": system_prompt})
                print("Conversation cleared.\n")
                continue

            messages = list(conversation_history)
            messages.append({"role": "user", "content": user_input})
            prompt = format_chat_prompt(tokenizer, messages)

            print("Model is generating a response...")
            response = generate_response(
                model,
                tokenizer,
                prompt,
                max_length=max_length,
                temperature=temperature,
            )

            print(f"\nModel: {response}\n")

            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": response})

            if len(conversation_history) > 20:
                if system_prompt:
                    conversation_history = [conversation_history[0]] + conversation_history[-19:]
                else:
                    conversation_history = conversation_history[-20:]

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as exc:
            print(f"\nError: {exc}\n")
            continue


def main():
    parser = argparse.ArgumentParser(description="Chat with a Hugging Face model in the terminal")
    parser.add_argument("--base_model", type=str, required=True, help="Base model name on Hugging Face")
    parser.add_argument("--lora_model", type=str, default=None, help="Path to trained LoRA weights")
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt for the assistant",
    )
    parser.add_argument("--max_length", type=int, default=512, help="Maximum number of new tokens in the reply")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")

    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.base_model, args.lora_model)
    chat_loop(
        model,
        tokenizer,
        system_prompt=args.system_prompt,
        max_length=args.max_length,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
