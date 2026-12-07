(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Embedding;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.Backend.Vulkan,PasLLM.Language.Tokenizer,PasLLM.Arch.Qwen3.Stack;

type TPasLLMEmbeddingBackend=(CPU,Vulkan);
     TPasLLMEmbeddingCancelQuery=function:boolean of object;
     EPasLLMEmbeddingCancelled=class(Exception);

     // How a text embedding model is loaded. Default(TPasLLMEmbeddingSettings) selects the CPU, no cancellation and
     // the model's limit of 8192 tokens.
     TPasLLMEmbeddingSettings=record
      Backend:TPasLLMEmbeddingBackend;
      // Index or name of the Vulkan device, empty for the first suitable one.
      VulkanDevice:string;
      VulkanValidation:boolean;
      // Asked by the embedding thread before each text and between the layers of the model; true raises
      // EPasLLMEmbeddingCancelled.
      IsCancelled:TPasLLMEmbeddingCancelQuery;
      // Most tokens of one text including the appended end token, zero for 8192. A longer text is cut at its end.
      MaxTokens:TPasLLMInt32;
     end;

     // Qwen3-Embedding-0.6B from its Hugging Face folder: documents and queries become L2-normalized vectors of the
     // last token's hidden state, with the end token appended as by the model's tokenizer. Queries carry an
     // instruction ("Instruct: <task>\nQuery:<query>"), documents none. A shorter vector keeps the leading
     // dimensions and is normalized again (Matryoshka representation). One instance serves one thread at a time;
     // a batch runs text by text.
     { TPasLLMTextEmbedding }
     TPasLLMTextEmbedding=class(TPasLLMQwen3Stack)
      private
       fPool:TPasMP;
       fContext:TPasLLMVulkanContext;
       fGPU:TPasLLMBackendVulkan;
       fTokenizer:TPasLLMLanguageTokenizer;
       fEmbeddings:TFileStream;
       fIsCancelled:TPasLLMEmbeddingCancelQuery;
       fMaxTokens:TPasLLMInt32;
       fEndToken:TPasLLMInt32;
       procedure CheckCancelled;
       procedure CheckDimensions(const aDimensions:TPasLLMInt32);
       procedure LayerDone(const aName:string;const aRows,aWidth:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray);
       function Run(const aIDs:TPasLLMInt32DynamicArray;const aDimensions:TPasLLMInt32;
                    const aCheckCancelled:boolean):TPasLLMFloatDynamicArray;
       procedure SetMaxTokens(const aMaxTokens:TPasLLMInt32);
       function GetVulkanValidationMessages:TPasLLMInt32;
      public
       constructor Create(const aDirectory:string;const aSettings:TPasLLMEmbeddingSettings);
       destructor Destroy; override;
       // The model input of a query: the instruction with the task, the default task for an empty one.
       class function QueryText(const aQuery:TPasLLMUTF8String;const aTask:TPasLLMUTF8String=''):TPasLLMUTF8String; static;
       // The token IDs the model sees for a text: cut to the token limit, with the end token appended.
       function Tokenize(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
       // Zero dimensions give the full width; otherwise 32 up to the width.
       function EmbedIDs(const aIDs:TPasLLMInt32DynamicArray;const aDimensions:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
       function EmbedDocument(const aText:TPasLLMUTF8String;const aDimensions:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
       function EmbedQuery(const aQuery:TPasLLMUTF8String;const aTask:TPasLLMUTF8String='';
                           const aDimensions:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
       function EmbedDocuments(const aTexts:array of TPasLLMUTF8String;const aDimensions:TPasLLMInt32=0):TPasLLMFloatDynamicArrayDynamicArray;
       function EmbedQueries(const aQueries:array of TPasLLMUTF8String;const aTask:TPasLLMUTF8String='';
                             const aDimensions:TPasLLMInt32=0):TPasLLMFloatDynamicArrayDynamicArray;
       // The L2-normalized last row of row-major hidden states, cut to the leading dimensions first (zero for all).
       class function Pool(const aStates:TPasLLMFloatDynamicArray;const aWidth,aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArray; static;
       // Cosine similarity, the dot product for normalized vectors; zero when a vector is zero.
       class function Cosine(const aLeft,aRight:TPasLLMFloatDynamicArray):TPasLLMDouble; static;
       // Zero restores the model's 8192.
       property MaxTokens:TPasLLMInt32 read fMaxTokens write SetMaxTokens;
       property VulkanValidationMessages:TPasLLMInt32 read GetVulkanValidationMessages;
     end;

// The task of the model's query prompt for retrieval.
const PasLLMEmbeddingDefaultTask='Given a web search query, retrieve relevant passages that answer the query';
      PasLLMEmbeddingDefaultMaxTokens=8192;
      PasLLMEmbeddingWidth=1024;
      PasLLMEmbeddingMinimumDimensions=32;

implementation

uses Math,PasJSON,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU;

// Layer count and longest sequence of Qwen3-Embedding-0.6B.
const EmbeddingLayers=28;
      EmbeddingPositions=32768;

{ TPasLLMTextEmbedding }

// Check the model configuration, open the backend and the weights, and load the tokenizer.
constructor TPasLLMTextEmbedding.Create(const aDirectory:string;const aSettings:TPasLLMEmbeddingSettings);
var Directory:string;
    Layers:TPasLLMCondLayers;
    Tensor:TPasLLMSafeTensorsTensor;
    Stream:TFileStream;
    Item:TPasJSONItem;
    Config:TPasJSONItemObject;

 function Field(const aName:TPasLLMUTF8String):TPasLLMInt64;
 begin
  result:=TPasJSON.GetInt64(Config.Properties[aName],-1);
 end;

begin

 // Settings and configuration are checked before any device or weight is opened.
 fIsCancelled:=aSettings.IsCancelled;
 SetMaxTokens(aSettings.MaxTokens);

 Directory:=IncludeTrailingPathDelimiter(aDirectory);
 Stream:=TFileStream.Create(Directory+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   if not (Item is TPasJSONItemObject) then begin
    raise EReadError.Create('Invalid text embedding configuration');
   end;
   Config:=TPasJSONItemObject(Item);
   if (((Field('hidden_size')<>PasLLMEmbeddingWidth) or (Field('num_hidden_layers')<>EmbeddingLayers)) or
       ((Field('num_attention_heads')<>16) or (Field('num_key_value_heads')<>8))) or
      ((TPasJSON.GetInt64(Config.Properties['head_dim'],PasLLMCondHeadDim)<>PasLLMCondHeadDim) or
       (TPasJSON.GetNumber(Config.Properties['rope_theta'],0.0)<>1000000.0)) then begin
    raise EReadError.Create('The text embedding supports the layout of Qwen3-Embedding-0.6B only');
   end;
  finally
   FreeAndNil(Item);
  end;
 finally
  FreeAndNil(Stream);
 end;

 // The compute backend outlives the layers that record work on it.
 fPool:=TPasMP.Create(-1,-1,8);
 if aSettings.Backend=TPasLLMEmbeddingBackend.Vulkan then begin
  fContext:=TPasLLMVulkanContext.Create(TPasLLMUTF8String(aSettings.VulkanDevice),aSettings.VulkanValidation);
  fGPU:=TPasLLMBackendVulkan.Create(fContext,fPool);
  Layers:=TPasLLMCondLayersGPU.Create(fGPU,fPool);
 end else begin
  Layers:=TPasLLMCondLayers.Create(fPool);
 end;
 inherited Create(aDirectory,Layers,nil,TPasLLMOffload.AllLayers);

 // Mapped projection weights are used in place, and a device keeps its upload, so that further texts neither read
 // nor upload them again. Without a mapping the CPU reads them for each text instead of holding a copy.
 if EncoderFile.MapReadOnly or assigned(fGPU) then begin
  KeepResidentWeights;
 end;

 Tensor:=Parameter(EncoderFile,'embed_tokens.weight',[-1,PasLLMEmbeddingWidth]);
 fEmbeddings:=TFileStream.Create(string(Tensor.SafeTensors.FileName),fmOpenRead or fmShareDenyWrite);
 fTokenizer:=TPasLLMLanguageTokenizer.CreateQwen3(Directory+'tokenizer.json',Tensor.Shape[0]);
 fEndToken:=fTokenizer.Vocabulary.Token('<|endoftext|>');

end;

destructor TPasLLMTextEmbedding.Destroy;
begin

 FreeAndNil(fEmbeddings);
 FreeAndNil(fTokenizer);

 // The layers and the device copies of the weights go before the backend they were recorded on.
 inherited Destroy;
 FreeAndNil(fGPU);
 FreeAndNil(fContext);
 FreeAndNil(fPool);

end;

procedure TPasLLMTextEmbedding.CheckCancelled;
begin
 if assigned(fIsCancelled) and fIsCancelled() then begin
  raise EPasLLMEmbeddingCancelled.Create('Text embedding cancelled');
 end;
end;

procedure TPasLLMTextEmbedding.CheckDimensions(const aDimensions:TPasLLMInt32);
begin
 if (aDimensions<>0) and ((aDimensions<PasLLMEmbeddingMinimumDimensions) or (aDimensions>PasLLMEmbeddingWidth)) then begin
  raise EArgumentException.Create('Text embedding dimensions must be zero or between 32 and 1024');
 end;
end;

procedure TPasLLMTextEmbedding.SetMaxTokens(const aMaxTokens:TPasLLMInt32);
begin
 if aMaxTokens=0 then begin
  fMaxTokens:=PasLLMEmbeddingDefaultMaxTokens;
 end else if (aMaxTokens<2) or (aMaxTokens>EmbeddingPositions) then begin
  raise EArgumentException.Create('Invalid token limit for the text embedding');
 end else begin
  fMaxTokens:=aMaxTokens;
 end;
end;

// The stack reports each finished layer here, which gives a cancellation point between layers.
procedure TPasLLMTextEmbedding.LayerDone(const aName:string;const aRows,aWidth:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray);
begin
 CheckCancelled;
end;

function TPasLLMTextEmbedding.GetVulkanValidationMessages:TPasLLMInt32;
begin
 if assigned(fContext) then begin
  result:=fContext.CountValidationMessages;
 end else begin
  result:=0;
 end;
end;

class function TPasLLMTextEmbedding.QueryText(const aQuery,aTask:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 if aTask='' then begin
  result:=(('Instruct: '+PasLLMEmbeddingDefaultTask)+#10'Query:')+aQuery;
 end else begin
  result:=(('Instruct: '+aTask)+#10'Query:')+aQuery;
 end;
end;

function TPasLLMTextEmbedding.Tokenize(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
begin

 // Special tokens written in the text stay special, as in the model's tokenizer; only the tokens that fit are encoded.
 result:=fTokenizer.Encode(aText,true,fMaxTokens-1);

 // The end token is appended after the text has been cut to leave room for it.
 if length(result)>=fMaxTokens then begin
  SetLength(result,fMaxTokens-1);
 end;
 SetLength(result,length(result)+1);
 result[length(result)-1]:=fEndToken;

end;

// The vector of a token sequence; aCheckCancelled asks for cancellation before the stack, where the caller has not just
// done so.
function TPasLLMTextEmbedding.Run(const aIDs:TPasLLMInt32DynamicArray;const aDimensions:TPasLLMInt32;
                                  const aCheckCancelled:boolean):TPasLLMFloatDynamicArray;
var States:TPasLLMFloatDynamicArray;
begin

 if (length(aIDs)<1) or (length(aIDs)>fMaxTokens) then begin
  raise EArgumentException.Create('Invalid token count for the text embedding');
 end;
 CheckDimensions(aDimensions);
 if aCheckCancelled then begin
  CheckCancelled;
 end;

 // The whole sequence passes the causal stack; its last row has seen every token.
 ModelLock.Acquire;
 try
  States:=Embeddings(EncoderFile,fEmbeddings,aIDs);
  States:=Stack(EncoderFile,'','',States,PasLLMEmbeddingWidth,EmbeddingLayers,nil,true,LayerDone);
 finally
  ModelLock.Release;
 end;

 result:=Pool(States,PasLLMEmbeddingWidth,aDimensions);

end;

function TPasLLMTextEmbedding.EmbedIDs(const aIDs:TPasLLMInt32DynamicArray;const aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=Run(aIDs,aDimensions,true);
end;

// A cancelled embedding stops before the text is tokenized.
function TPasLLMTextEmbedding.EmbedDocument(const aText:TPasLLMUTF8String;const aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 CheckDimensions(aDimensions);
 CheckCancelled;
 result:=Run(Tokenize(aText),aDimensions,false);
end;

// A cancelled embedding stops before the query is tokenized.
function TPasLLMTextEmbedding.EmbedQuery(const aQuery,aTask:TPasLLMUTF8String;const aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 CheckDimensions(aDimensions);
 CheckCancelled;
 result:=Run(Tokenize(QueryText(aQuery,aTask)),aDimensions,false);
end;

function TPasLLMTextEmbedding.EmbedDocuments(const aTexts:array of TPasLLMUTF8String;const aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArrayDynamicArray;
var Index:TPasLLMInt32;
begin
 result:=nil;
 SetLength(result,length(aTexts));
 for Index:=0 to length(aTexts)-1 do begin
  result[Index]:=EmbedDocument(aTexts[Index],aDimensions);
 end;
end;

function TPasLLMTextEmbedding.EmbedQueries(const aQueries:array of TPasLLMUTF8String;const aTask:TPasLLMUTF8String;
                                           const aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArrayDynamicArray;
var Index:TPasLLMInt32;
begin
 result:=nil;
 SetLength(result,length(aQueries));
 for Index:=0 to length(aQueries)-1 do begin
  result[Index]:=EmbedQuery(aQueries[Index],aTask,aDimensions);
 end;
end;

class function TPasLLMTextEmbedding.Pool(const aStates:TPasLLMFloatDynamicArray;const aWidth,aDimensions:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index,Last:TPasLLMSizeInt;
    Norm:TPasLLMDouble;
    Dimensions:TPasLLMInt32;
begin

 Dimensions:=aDimensions;
 if Dimensions=0 then begin
  Dimensions:=aWidth;
 end;
 if (((aWidth<1) or (length(aStates)<aWidth)) or ((length(aStates) mod aWidth)<>0)) or
    ((Dimensions<1) or (Dimensions>aWidth)) then begin
  raise EArgumentException.Create('Invalid hidden states for embedding pooling');
 end;

 // The last token sees the entire text through causal attention.
 result:=nil;
 SetLength(result,Dimensions);
 Last:=length(aStates)-aWidth;
 Norm:=0.0;
 for Index:=0 to Dimensions-1 do begin
  Norm:=Norm+sqr(TPasLLMDouble(aStates[Last+Index]));
 end;

 Norm:=1.0/max(sqrt(Norm),1e-12);
 for Index:=0 to Dimensions-1 do begin
  result[Index]:=aStates[Last+Index]*Norm;
 end;

end;

class function TPasLLMTextEmbedding.Cosine(const aLeft,aRight:TPasLLMFloatDynamicArray):TPasLLMDouble;
var Index:TPasLLMSizeInt;
    Dot,LeftNorm,RightNorm:TPasLLMDouble;
begin

 if (length(aLeft)<>length(aRight)) or (length(aLeft)=0) then begin
  raise EArgumentException.Create('Cosine similarity needs two vectors of the same length');
 end;

 Dot:=0.0;
 LeftNorm:=0.0;
 RightNorm:=0.0;
 for Index:=0 to length(aLeft)-1 do begin
  Dot:=Dot+(TPasLLMDouble(aLeft[Index])*aRight[Index]);
  LeftNorm:=LeftNorm+sqr(TPasLLMDouble(aLeft[Index]));
  RightNorm:=RightNorm+sqr(TPasLLMDouble(aRight[Index]));
 end;

 if (LeftNorm>0.0) and (RightNorm>0.0) then begin
  result:=Dot/sqrt(LeftNorm*RightNorm);
 end else begin
  result:=0.0;
 end;

end;

end.
