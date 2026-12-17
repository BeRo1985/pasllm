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
unit PasLLM.Music.Flash.Inputs;
{$i PasLLM.inc}

// The portable JSON format exchanges prompt and sampler settings independently of local model paths.
interface

uses PasLLM.Types,PasLLM.Music;

// Portable inputs for a new song. Paths and runtime bindings are always local.
function PasLLMFlashReadInputs(const aJSON:TPasLLMUTF8String):TPasLLMMusicRequest;

// The exported document contains direct generation inputs and runtime information.
function PasLLMFlashWriteInputs(const aRequest:TPasLLMMusicRequest):TPasLLMUTF8String;

implementation

uses SysUtils,Math,PasJSON,PasLLM.Arch.ACEMusic.LM,PasLLM.Arch.ACEMusic.DiT,PasLLM.Music.Flash;

// The wire format names stages and solvers independently of Pascal enum ordinals.
const InputFormat='acemusic-generation-inputs';
      StageName:array[TPasLLMFlashStage] of TPasLLMUTF8String=('plan','abc','music');
      SolverName:array[TPasLLMFlashSolver] of TPasLLMUTF8String=('midpoint','euler','ab3');
      MaxSeed=9007199254740991;

// A required child must be an object.
function Child(const aParent:TPasJSONItemObject;const aName:TPasLLMUTF8String):TPasJSONItemObject;
var Item:TPasJSONItem;
begin
 Item:=aParent.Properties[aName];
 if not (Item is TPasJSONItemObject) then begin
  raise EConvertError.Create('Missing Flash input object '+string(aName));
 end;
 result:=TPasJSONItemObject(Item);
end;

// An absent numeric option retains its default while explicit values must satisfy the range.
function Number(const aParent:TPasJSONItemObject;const aName:TPasLLMUTF8String;
                const aLow,aHigh:TPasLLMDouble;const aInteger:boolean=true):TPasLLMDouble;
var Item:TPasJSONItem;
begin
 Item:=aParent.Properties[aName];
 result:=0.0;
 if (not assigned(Item)) or (Item is TPasJSONItemNull) then begin
  exit;
 end;
 result:=TPasJSON.GetNumber(Item);
 if (not (Item is TPasJSONItemNumber)) or (not (result>=aLow)) or (not (result<=aHigh)) or
    (aInteger and (frac(result)<>0.0)) then begin
  raise EConvertError.Create('Invalid or unsupported Flash input '+string(aName));
 end;
end;

// Only direct prompts without external references can be reconstructed from portable inputs.
function PasLLMFlashReadInputs(const aJSON:TPasLLMUTF8String):TPasLLMMusicRequest;
var Item,Adapter:TPasJSONItem;
    Empty:TPasLLMMusicRequest;
    Root,Runtime,Options,Values:TPasJSONItemObject;
    Stage:TPasLLMFlashStage;
    Solver,Meter:TPasLLMUTF8String;
begin

 // The format and version determine how the option fields are interpreted.
 FillChar(Empty,SizeOf(TPasLLMMusicRequest),#0);
 result:=Empty;
 result.Model:=TPasLLMMusicModel.ACEMusicV1Flash;
 Item:=TPasJSON.Parse(aJSON,[],TPasJSONEncoding.UTF8);
 try
  if not (Item is TPasJSONItemObject) then begin
   raise EConvertError.Create('Expected Flash inputs JSON');
  end;
  Root:=TPasJSONItemObject(Item);
  Options:=Child(Root,'options');
  Runtime:=Child(Root,'runtime');
  Adapter:=Runtime.Properties['lora'];
  if (TPasJSON.GetString(Root.Properties['format'])<>InputFormat) or (Number(Root,'version',1,1)<>1) or
     (TPasJSON.GetString(Runtime.Properties['model'])<>'flash') or
     (assigned(Adapter) and not (Adapter is TPasJSONItemNull)) or
     (not (Options.Properties['seed'] is TPasJSONItemNumber)) or
     (not (Options.Properties['caption'] is TPasJSONItemString)) or
     (not (Options.Properties['lyrics'] is TPasJSONItemString)) or
     (not (Options.Properties['music'] is TPasJSONItemBoolean)) or
     (not (Options.Properties['abc'] is TPasJSONItemBoolean)) or
     (not (Options.Properties['streaming'] is TPasJSONItemBoolean)) or
     assigned(Options.Properties['score']) or assigned(Options.Properties['upload']) or
     assigned(Options.Properties['reference_id']) then begin
   raise EConvertError.Create('Expected direct Flash inputs version 1 without a bound adapter or reference');
  end;

  // The prompt, seed and timing settings determine the song to generate.
  result.Caption:=TPasJSON.GetString(Options.Properties['caption']);
  result.Lyrics:=TPasJSON.GetString(Options.Properties['lyrics']);
  result.Seed:=trunc(Number(Options,'seed',0,MaxSeed));
  result.Flash.Duration:=Number(Options,'duration',0.08,600,false);
  result.Flash.MaxSeconds:=Number(Options,'max_duration',0.08,600,false);
  result.Flash.Tempo:=Number(Options,'bpm',0.08,300,false);
  result.Steps:=trunc(Number(Options,'steps',1,100));
  result.Flash.Redo:=trunc(Number(Options,'redo',12,32));
  result.Flash.WholeSong:=not TPasJSON.GetBoolean(Options.Properties['streaming']);
  result.Flash.ScoreOnly:=not TPasJSON.GetBoolean(Options.Properties['music']);
  if TPasJSON.GetBoolean(Options.Properties['abc']) then begin
   result.Plan:=TPasLLMMusicPlan.Full;
  end else if result.Flash.ScoreOnly then begin
   raise EConvertError.Create('Flash inputs disable both audio and score');
  end;

  // Musical overrides remain separate from the original caption.
  result.VocalLanguage:=TPasJSON.GetString(Options.Properties['language']);
  result.KeyScale:=TPasJSON.GetString(Options.Properties['keyscale']);
  Meter:=TPasJSON.GetString(Options.Properties['timesignature']);
  if Meter<>'' then begin
   result.TimeSignature:=StrToInt(string(Meter));
  end;
  result.Flash.PlanCaption:=TPasJSON.GetString(Options.Properties['plan_caption']);
  result.Flash.PlanCaptionPrompt:=TPasJSON.GetBoolean(Options.Properties['plan_caption_prompt']);

  // Historical Euler names also encode a default number of intervals.
  Solver:=TPasJSON.GetString(Options.Properties['sampler'],'midpoint');
  if Solver='ab3' then begin
   result.Flash.Solver:=TPasLLMFlashSolver.AB3;
  end else if (Solver='euler') or (Solver='euler16') or (Solver='euler50') then begin
   result.Flash.Solver:=TPasLLMFlashSolver.Euler;
   if (Solver='euler50') and (result.Steps=0) then begin
    result.Steps:=50;
   end;
  end else if Solver<>'midpoint' then begin
   raise EConvertError.Create('Unknown Flash sampler');
  end;

  // The nested sampler entries must cover all three generation stages.
  if assigned(Options.Properties['sampling']) then begin
   for Stage:=low(TPasLLMFlashStage) to high(TPasLLMFlashStage) do begin
    Values:=Child(Child(Options,'sampling'),StageName[Stage]);
    result.Flash.Sampling[Stage].Temperature:=Number(Values,'temperature',0.05,2,false);
    result.Flash.Sampling[Stage].TopK:=trunc(Number(Values,'top_k',1,1000));
    result.Flash.Sampling[Stage].TopP:=Number(Values,'top_p',0.01,1,false);
    result.Flash.Sampling[Stage].Penalty:=Number(Values,'penalty',1,2,false);
    result.Flash.Sampling[Stage].Window:=trunc(Number(Values,'window',0,100));
    if (result.Flash.Sampling[Stage].TopK=0) or not (Values.Properties['window'] is TPasJSONItemNumber) then begin
     raise EConvertError.Create('Incomplete Flash sampling controls');
    end;
   end;
  end;
 finally
  FreeAndNil(Item);
 end;
end;

// Serialization uses a private copy so default expansion leaves the caller's request unchanged.
function PasLLMFlashWriteInputs(const aRequest:TPasLLMMusicRequest):TPasLLMUTF8String;
var Root,Options,Runtime,Sampling,Values:TPasJSONItemObject;
    Stage:TPasLLMFlashStage;
    Request:TPasLLMMusicRequest;
    Precision:TPasLLMUTF8String;
begin

 // The portable format cannot reproduce local file or session bindings.
 Request:=aRequest;
 if (Request.Model<>TPasLLMMusicModel.ACEMusicV1Flash) or (Request.Adapter<>'') or (Request.ABC<>'') or
    (length(Request.Source)>0) or (length(Request.Flash.Resume.Codes)>0) or (Request.Seed>MaxSeed) or
    (not Request.Score.IsEmpty) or (Request.Steps>100) or (Trim(string(Request.Caption))='') then begin
  raise EArgumentException.Create(
   'Portable inputs require a direct Flash prompt, at most 100 steps and a JSON-safe seed');
 end;
 PasLLMPrepareFlash(Request);

 // Runtime information describes the original rendering environment.
 Root:=TPasJSONItemObject.Create;
 try
  Root.Add('format',TPasJSONItemString.Create(InputFormat));
  Root.Add('version',TPasJSONItemNumber.Create(1));
  Runtime:=TPasJSONItemObject.Create;
  Root.Add('runtime',Runtime);
  Runtime.Add('model',TPasJSONItemString.Create('flash'));
  Runtime.Add('fixed_window',TPasJSONItemBoolean.Create(Request.Flash.FixedWindow));
  Runtime.Add('lora',TPasJSONItemNull.Create);
  if Request.Flash.Depth=0 then begin
   Request.Flash.Depth:=2;
  end;
  Runtime.Add('loop_depth',TPasJSONItemNumber.Create(Request.Flash.Depth));
  Precision:='BF16';
  if Request.LanguageModel='lm-int4' then begin
   Precision:='4-bit';
  end else if Request.LanguageModel='lm-int8' then begin
   Precision:='8-bit';
  end else if Request.LanguageModel<>'lm' then begin
   Precision:=TPasLLMUTF8String(UpperCase(copy(Request.LanguageModel,4,MaxInt)));
  end;
  Runtime.Add('flash_precision',TPasJSONItemString.Create(Precision));

  // The options object holds the reproducible generation controls.
  Options:=TPasJSONItemObject.Create;
  Root.Add('options',Options);
  Options.Add('caption',TPasJSONItemString.Create(Request.Caption));
  Options.Add('lyrics',TPasJSONItemString.Create(Request.Lyrics));
  Options.Add('seed',TPasJSONItemNumber.Create(Request.Seed));
  Options.Add('music',TPasJSONItemBoolean.Create(not Request.Flash.ScoreOnly));
  Options.Add('abc',TPasJSONItemBoolean.Create(Request.Plan in [TPasLLMMusicPlan.Full,TPasLLMMusicPlan.Melody]));
  Options.Add('streaming',TPasJSONItemBoolean.Create(not Request.Flash.WholeSong));
  Options.Add('sampler',TPasJSONItemString.Create(SolverName[Request.Flash.Solver]));
  Options.Add('steps',TPasJSONItemNumber.Create(Request.Steps));
  Options.Add('redo',TPasJSONItemNumber.Create(Request.Flash.Redo));

  // Optional plan values are omitted when the model chooses them.
  if Request.Flash.Duration>0 then begin
   Options.Add('duration',TPasJSONItemNumber.Create(Request.Flash.Duration));
  end;
  if Request.Flash.MaxSeconds>0 then begin
   Options.Add('max_duration',TPasJSONItemNumber.Create(Request.Flash.MaxSeconds));
  end;
  if Request.Flash.Tempo>0 then begin
   Options.Add('bpm',TPasJSONItemNumber.Create(Request.Flash.Tempo));
  end;
  if Request.VocalLanguage<>'' then begin
   Options.Add('language',TPasJSONItemString.Create(Request.VocalLanguage));
  end;
  if Request.KeyScale<>'' then begin
   Options.Add('keyscale',TPasJSONItemString.Create(Request.KeyScale));
  end;
  if Request.TimeSignature>0 then begin
   Options.Add('timesignature',TPasJSONItemString.Create(TPasLLMUTF8String(IntToStr(Request.TimeSignature))));
  end;
  if Request.Flash.PlanCaption<>'' then begin
   Options.Add('plan_caption',TPasJSONItemString.Create(Request.Flash.PlanCaption));
   Options.Add('plan_caption_prompt',TPasJSONItemBoolean.Create(Request.Flash.PlanCaptionPrompt));
  end;

  // The explicit sampling parameters avoid relying on another client's defaults.
  Sampling:=TPasJSONItemObject.Create;
  Options.Add('sampling',Sampling);
  for Stage:=low(TPasLLMFlashStage) to high(TPasLLMFlashStage) do begin
   Values:=TPasJSONItemObject.Create;
   Sampling.Add(StageName[Stage],Values);
   Values.Add('temperature',TPasJSONItemNumber.Create(Request.Flash.Sampling[Stage].Temperature));
   Values.Add('top_k',TPasJSONItemNumber.Create(Request.Flash.Sampling[Stage].TopK));
   Values.Add('top_p',TPasJSONItemNumber.Create(Request.Flash.Sampling[Stage].TopP));
   Values.Add('penalty',TPasJSONItemNumber.Create(Request.Flash.Sampling[Stage].Penalty));
   Values.Add('window',TPasJSONItemNumber.Create(Request.Flash.Sampling[Stage].Window));
  end;
  result:=TPasLLMUTF8String(TPasJSON.Stringify(Root,true))+#10;
 finally
  FreeAndNil(Root);
 end;
end;

end.
