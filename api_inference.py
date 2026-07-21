import pandas as pd
import argparse
import random
import copy
import os
import json
import time
import openai
import tiktoken
from tqdm import tqdm


def load_dataset(dataset_name):
    df = pd.read_csv(dataset_name)
    df_str = df.iloc[:].to_string(index=False, header=False)
    df_str_list = df_str.split('\n')
    df_str_list = [f.strip() for f in df_str_list]
    return df_str_list


def get_inference_prompt(args):
    prompt_file = os.path.join(args.prompt_folder, args.prompt_file)
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt_dict = json.load(f)
    print(f'Extracting {args.dataset} {args.subtask} task(s) Inference prompt ....')
    if args.dataset in list(prompt_dict.keys()) and not args.subtask:
        prompt = prompt_dict[args.dataset]
    elif args.subtask:
        prompt = prompt_dict[args.dataset][args.subtask]
    else:
        raise NotImplementedError(f"""No data knowledge prompt for task {args.dataset} {args.subtask}.""")
    return prompt


def num_tokens(text, encoding):
    return len(encoding.encode(text))


def split_smile_list(smile_content_list, dk_prompt, encoding, list_num, token_limitation):
    """
    Each list can be directly fed into the model (mirrors original inference.py logic,
    using tiktoken instead of a local HF tokenizer).
    """
    all_smile_content = dk_prompt + '\n' + '\n'.join(smile_content_list)
    token_num_all_smile = num_tokens(all_smile_content, encoding)
    if token_num_all_smile > token_limitation:  # Need to do split
        list_of_smile_label_lists = []
        for _ in tqdm(range(list_num)):
            current_list = []
            cp_smile_content_list = copy.deepcopy(smile_content_list)
            current_prompt_len = num_tokens(dk_prompt, encoding)
            while current_prompt_len <= token_limitation:
                if cp_smile_content_list:
                    smile_label = random.choice(cp_smile_content_list)
                    smile_prompt = dk_prompt + '\n' + '\n'.join(current_list) + '\n' + smile_label
                    current_prompt_len = num_tokens(smile_prompt, encoding)
                    if current_prompt_len > token_limitation:
                        cp_smile_content_list.remove(smile_label)
                    else:
                        current_list.append(smile_label)
                        cp_smile_content_list.remove(smile_label)
                else:
                    break
            list_of_smile_label_lists.append(current_list)
    else:
        list_of_smile_label_lists = [[sc + '\n' for sc in smile_content_list]]
    return list_of_smile_label_lists


def query_api(prompt_text, args, max_tokens):
    while True:
        try:
            response = openai.ChatCompletion.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=max_tokens,
                temperature=0.5,
            )
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API error: {e}")
            time.sleep(5)


def get_model_response(list_of_smile_label_lists, dk_prompt, args, encoding):
    input_list = [dk_prompt + '\n' + '\n'.join(s) for s in list_of_smile_label_lists]
    response_list = []
    for smile_label in input_list:
        prompt_text = smile_label.strip()
        len_prompt = num_tokens(prompt_text, encoding)
        print(prompt_text)
        max_new_token = max(args.response_token_limit - len_prompt, 256)
        generated_text = query_api(prompt_text, args, max_new_token)
        print(generated_text)
        response_list.append(generated_text)
    return response_list


def main():
    if args.dataset in ["alpha", "c_v", "Delta_epsilon", "epsilon_HOMO",
                        "epsilon_LUMO", "G", "H", "mu", "R^2", "U_0", "U", "ZPVE"]:
        file_folder = os.path.join(args.input_folder, 'qm9')
    else:
        file_folder = os.path.join(args.input_folder, args.dataset)
    if args.subtask == "":
        train_file_name = args.dataset + '_train.csv'
    else:
        train_file_name = args.subtask + '_train.csv'
    train_file_path = os.path.join(file_folder, train_file_name)
    smile_label_list = load_dataset(train_file_path)

    encoding = tiktoken.get_encoding("cl100k_base")
    dk_prompt = get_inference_prompt(args)

    list_of_smile_label_lists = split_smile_list(smile_label_list, dk_prompt, encoding, args.list_num, args.input_token_limit)
    print(f'Split into {len(list_of_smile_label_lists)} lists')

    output_file_folder = os.path.join(args.output_folder, args.model, args.dataset)
    if args.subtask:
        output_file_name = f"{args.model}_{args.dataset}_{args.subtask}_dk_response_sample_{args.list_num}.txt"
    else:
        if args.dataset in ["alpha", "c_v", "Delta_epsilon", "epsilon_HOMO",
                            "epsilon_LUMO", "G", "H", "mu", "R^2", "U_0", "U", "ZPVE"]:
            output_file_name = f"{args.model}_qm9_{args.dataset}_dk_response_sample_{args.list_num}.txt"
            output_file_folder = os.path.join(args.output_folder, args.model, 'qm9')
        else:
            output_file_name = f"{args.model}_{args.dataset}_dk_response_sample_{args.list_num}.txt"
    if not os.path.exists(output_file_folder):
        os.makedirs(output_file_folder)
    output_file = os.path.join(output_file_folder, output_file_name)

    print(f'Start getting response from model {args.model}....')
    response_list = get_model_response(list_of_smile_label_lists, dk_prompt, args, encoding)
    with open(output_file, 'w', encoding='utf-8') as f:
        for response in response_list:
            f.write(response)
            f.write("\n\n================================\n\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt_folder', type=str, default='prompt_file', help='Prompt file folder')
    parser.add_argument('--prompt_file', type=str, default='inference_prompt.json', help='Inference prompt json file')
    parser.add_argument('--input_folder', type=str, default='scaffold_datasets', help="load training dataset")
    parser.add_argument('--output_folder', type=str, default='inference_model_response')
    parser.add_argument('--dataset', type=str, default='bbbp', help='dataset name')
    parser.add_argument('--subtask', type=str, default='', help='subtask of tox21/sider dataset')
    parser.add_argument('--list_num', type=int, default=30, help='number of lists for model inference')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                         help='Any model name supported by your API provider (e.g. avalai.com)')
    parser.add_argument('--api_key', type=str, required=True, help='avalai.com (or OpenAI) API key')
    parser.add_argument('--api_base', type=str, default='https://api.openai.com/v1',
                         help='API base url (set to your avalai.com endpoint to use avalai)')
    parser.add_argument('--input_token_limit', type=int, default=1536,
                         help='Token budget for the input prompt (mirrors original 3/4 * 2048 default)')
    parser.add_argument('--response_token_limit', type=int, default=2048,
                         help='Token budget for prompt+response combined (mirrors original setting)')
    args = parser.parse_args()

    openai.api_key = args.api_key
    openai.api_base = args.api_base

    main()