import argparse
import os
import json
import time
from pathlib import Path

from llm_client import LLMClient, LLMConfig


def get_synthesize_prompt():
    """
    Read prompt json file to load prompt for the task, 
    return a task name list and a prompt list
    """
    prompt_file = os.path.join(args.input_folder, args.input_file)
    pk_prompt_list = []
    task_list = []
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt_dict = json.load(f)
    
    # Use _big for API models (as in original for non-HF models)
    dataset_key = args.dataset + "_big"
    print(f'Extracting {dataset_key} dataset prior knowledge prompt ....')
    
    if not args.subtask:
        task_list.append(args.dataset)
        pk_prompt_list.append(prompt_dict[dataset_key])
    elif args.subtask:  # for tox21 and sider
        print(f"Extracting {args.subtask} task prior knowledge prompt ....")
        task_list.append(args.dataset + "_" + args.subtask)
        pk_prompt_list.append(prompt_dict[dataset_key][args.subtask])
    else:
        raise NotImplementedError(f"""No prior knowledge prompt for task {args.dataset}.""")
    
    return task_list, pk_prompt_list


def get_pk_model_response(client, pk_prompt_list):
    """Query LLM API using the loaded prompts"""
    response_list = []
    
    for pk_prompt in pk_prompt_list:
        print("\n[synthesize] Querying model...")
        print("Prompt preview:", pk_prompt[:300] + "..." if len(pk_prompt) > 300 else pk_prompt)
        
        # Use the raw prompt from JSON as the main instruction
        generated_text = client.chat(
            pk_prompt.strip(),
            max_tokens=2048,
            temperature=0.3
        )
        
        print("Response preview:", generated_text[:500] + "..." if len(generated_text) > 500 else generated_text)
        response_list.append(generated_text)
    
    return response_list


def main():
    # Initialize client
    api_key = getattr(args, 'api_key', None) or os.environ.get("OPENAI_API_KEY", "")
    cfg = LLMConfig(
        api_key=api_key,
        base_url=getattr(args, 'base_url', "https://api.openai.com/v1"),
        model=args.model
    )
    client = LLMClient(cfg)
    
    # Load prompts from JSON (same as original)
    task_list, pk_prompt_list = get_synthesize_prompt()
    
    # Generate responses
    response_list = get_pk_model_response(client, pk_prompt_list)
    
    # Save output (same structure as original)
    output_file_folder = os.path.join(args.output_folder, args.model, args.dataset)
    if not os.path.exists(output_file_folder):
        os.makedirs(output_file_folder)
    
    subtask_name = "_" + args.subtask if args.subtask != '' else ''
    output_file = os.path.join(output_file_folder, f'{args.model}{subtask_name}_pk_response.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for i in range(len(task_list)):
            f.write(f'task name: {task_list[i]}\n')
            f.write('Response from model: \n')
            f.write(response_list[i])
            f.write("\n\n================================\n\n")
    
    print(f"[synthesize] Saved -> {output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='bbbp', help='dataset/task name')
    parser.add_argument('--subtask', type=str, default='', help='subtask of tox21/sider dataset')
    parser.add_argument('--model', type=str, default='gpt-4o-mini', help='LLM model name')
    parser.add_argument('--input_folder', type=str, default='prompt_file', help='Synthesize prompt file folder')
    parser.add_argument('--input_file', type=str, default='synthesize_prompt.json', help='synthesize prompt json file')
    parser.add_argument('--output_folder', type=str, default='synthesize_model_response', help='Synthesize output folder')
    parser.add_argument('--api_key', type=str, default='', help='API key')
    parser.add_argument('--base_url', type=str, default='https://api.openai.com/v1', help='API base URL')

    args = parser.parse_args()

    start = time.time()
    main()
    end = time.time()
    print(f"Synthesize/Time elapsed: {end-start:.1f} seconds")