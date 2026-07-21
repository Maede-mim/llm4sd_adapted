import argparse
import os
import json
import time
import openai


def get_synthesize_prompt(args):
    """
    Read prompt json file to load prompt for the task, return a task name list and a prompt list
    """
    prompt_file = os.path.join(args.input_folder, args.input_file)
    pk_prompt_list = []
    task_list = []
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt_dict = json.load(f)
    dataset_key = args.dataset + ("_small" if args.prompt_size == 'small' else "_big")
    print(f'Extracting {dataset_key} dataset prior knowledge prompt ....')
    if not args.subtask:
        task_list.append(args.dataset)
        pk_prompt_list.append(prompt_dict[dataset_key])
    else:  # for tox21 and sider
        print(f"Extracting {args.subtask} task prior knowledge prompt ....")
        task_list.append(args.dataset + "_" + args.subtask)
        pk_prompt_list.append(prompt_dict[dataset_key][args.subtask])
    return task_list, pk_prompt_list


def query_api(prompt_text, args):
    while True:
        try:
            response = openai.ChatCompletion.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=2000,
                temperature=0.5,
            )
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API error: {e}")
            time.sleep(5)


def get_pk_model_response(pk_prompt_list, args):
    response_list = []
    for pk_prompt in pk_prompt_list:
        print(pk_prompt)
        generated_text = query_api(pk_prompt.strip(), args)
        print(generated_text)
        response_list.append(generated_text)
    return response_list


def main():
    task_list, pk_prompt_list = get_synthesize_prompt(args)
    response_list = get_pk_model_response(pk_prompt_list, args)

    output_file_folder = os.path.join(args.output_folder, args.model, args.dataset)
    if args.subtask != '':
        subtask_name = "_" + args.subtask
    else:
        subtask_name = ''
    output_file = os.path.join(output_file_folder, f'{args.model}{subtask_name}_pk_response.txt')
    if not os.path.exists(output_file_folder):
        os.makedirs(output_file_folder)
    with open(output_file, 'w', encoding='utf-8') as f:
        for i in range(len(task_list)):
            f.write(f'task name: {task_list[i]}\n')
            f.write('Response from model: \n')
            f.write(response_list[i])
            f.write("\n\n================================\n\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='bbbp', help='dataset/task name')
    parser.add_argument('--subtask', type=str, default='', help='subtask of tox21/sider dataset')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                         help='Any model name supported by your API provider (e.g. avalai.com)')
    parser.add_argument('--prompt_size', type=str, default='big', choices=['small', 'big'],
                         help='Use "small" (20 rules) or "big" (30/50 rules) prompt set, matching paper settings')
    parser.add_argument('--input_folder', type=str, default='prompt_file', help='Synthesize prompt file folder')
    parser.add_argument('--input_file', type=str, default='synthesize_prompt.json', help='synthesize prompt json file')
    parser.add_argument('--output_folder', type=str, default='synthesize_model_response', help='Synthesize output folder')
    parser.add_argument('--api_key', type=str, required=True, help='avalai.com (or OpenAI) API key')
    parser.add_argument('--api_base', type=str, default='https://api.openai.com/v1',
                         help='API base url (set to your avalai.com endpoint to use avalai)')
    args = parser.parse_args()

    openai.api_key = args.api_key
    openai.api_base = args.api_base

    start = time.time()
    main()
    end = time.time()
    print(f"Synthesize/Time elapsed: {end-start} seconds")